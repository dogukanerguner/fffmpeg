# Changelog

## 1.6.1 — 2027-01-02

- `libfffh265` could stop for good with several threads, in very rare cases (found by reading the code; 760,000 pictures coded to provoke it went through).
- `libfffh265` on film grain and noise: fewer bits at equal quality, and at `slow` no longer behind libx265 on the clips tried. Its files are about as large as libx265's at the same CRF.
- `libfffh265` on slides, text and other drawn pictures: exact copies are found in earlier pictures and small blocks are coded without a transform where that is better.
- `libfffh265` without B pictures (`-bf 0`, `-tune zerolatency`) writes P slices: ffmpeg made up equal times of decoding when it read such a stream from MPEG-TS. Files get 0.4 to 9 % larger by this.

## 1.6.0 — 2027-01-02

- **H.265 encoder** `libfffh265` in Rust, written from the specification: `-c:v libx265` or `hevc` with its presets, `-crf`, `-qp`, `-b:v`, `-maxrate`, two passes and most of `-x265-params`;
  4:2:0, 4:2:2, 4:4:4 and gray with 8, 10 and 12 bits, lossless coding. Measurements and options are in [COMMAND-LINE.md](docs/COMMAND-LINE.md#h265-encoding-libfffh265).
- **macOS:** `-c:v hevc`, `h265` and `libx265` select this encoder and no longer the hardware, as `hevc` selects libx265 in ffmpeg. `-c:v hevc_videotoolbox` is the hardware as before: many times faster, and larger at the same quality.
- **`-c:v smart` for H.265**: exact cuts, joins and filters on a part of the time, as for H.264. Open groups of pictures are copied, HDR10 data stays. What was checked is in [COMMAND-LINE.md](docs/COMMAND-LINE.md#exact-cuts-without-encoding-everything--cv-smart).
- **HDR10 and Dolby Vision in containers**: the mastering display and MaxCLL/MaxFALL are read from MP4, MOV, Matroska and from H.264, H.265 and AV1 pictures, and written to MP4, MOV (`mdcv`, `clli`) and Matroska,
  with `-c copy` and by encoders; libfffh265 and libx264 put them into the stream too. Dolby Vision's configuration goes along with `-c copy`, into MP4 with `-strict unofficial`. `ffprobe` shows all three.
- MP4: `-ss 0` in front of an input passes over the first packet of AAC that lies before 0, as in ffmpeg.
  Positions within the first packet (`-ss 0.01`) lost up to 21 ms of sound at the start (one packet at 48 kHz).
- The colours that raw H.264 and H.265 streams and MPEG-TS name are kept with `-c copy` (`colr` in MP4), as by ffmpeg.
- macOS: streams that go from one H.265 encoder to another with other coding tree blocks no longer lose pictures in the hardware decoder.
- `gradients` with three colours or more: `circular` and `spiral` go through all of them once around the point and back to the first, as in ffmpeg. They went to the last and back.
- macOS: H.265 files **without colour** (`gray`, 8 and 10 bits) were decoded by the hardware into `yuv420p`: levels could be off, and the last row of odd heights was wrong. They go to our own decoder now, which gives ffmpeg's pictures.
- macOS: **RGB** in H.265 (`gbrp`) was decoded by the hardware as `yuv444p`, with wrong colours after a conversion. It goes to our own decoder too.
- Gray and RGB H.265 converted to YUV got full-range samples where ffmpeg gives limited range.

## 1.5.0 — 2027-01-01

- **VP9 decoding is faster**: with several threads columns of tiles and pictures are decoded side by side, the coefficients included. Three 1080p streams of libvpx-vp9 take 0.37 to 0.59 times the elapsed time of 1.4.0 with all
  cores of an Apple M5 and 0.48 to 0.70 times its processor time with one thread. Against ffmpeg that is 0.6 to 1.05 times the elapsed time and, with one thread, 0.97 to 1.08 times the processor time.
  The pictures do not depend on the number of threads, nor do those of damaged files.
- `-xerror` also stops at errors that a decoder reports with a later packet.
- A VP9 picture with a tile that ends too early is still shown, but is now a decoding error.
- Filter **`unpremultiply`** (`inplace=1`), and pictures know whether their colours are multiplied by alpha: `premultiply=inplace=1,tmix,...,unpremultiply=inplace=1` gives ffmpeg's samples in 8, 10 and 12 bits.
  `setparams=alpha_mode=` sets the mark.
- **libfffh264 on soft gradients**: in pictures that move, errors of one level no longer add up from picture to picture, and a picture that is a gradient without dither is recognised and coded finer from `veryfast` on,
  with two B pictures in a row at most. At the same CRF gradients now look as from libx264: with `medium` 0.2 dB below it with 10 % fewer bytes, 8 % fewer bits at equal PSNR (14 clips, CRF 18–28). Six new clips: 0.3 dB, 10 % and 6 %;
  the worst is a circular gradient that turns, 1.1 dB below with 28 % more bytes. Coding such clips takes 1.9 times the instructions with `medium` and 1.5 times with `faster`, other video about 1 % more or less in the mean.
  In all video errors of the mean of an 8x8 block count more in smooth areas: over 16x16 samples they are about 10 % lower (`medium`, films and other clips), at 0.2 % more bits or none. Faint dithered backgrounds in films still show larger steps than from libx264.
- libfffh264: a **hard edge** three samples in front of an intra macroblock in a P or B picture lost up to 55 levels to the deblocking filter, in every picture of a still. Colour bars with a counter: 27 % fewer bits than libx264 at equal PSNR with `medium` (CRF 17–32), where it was 4 % fewer.

## 1.4.0 — 2027-01-01

- **VP9 decoder** in Rust, written from the specification: profiles 0 to 3 (8, 10 and 12 bits, 4:2:0 to 4:4:4 and RGB), scaled references, tiles,
  several threads. It gives ffmpeg's pictures bit for bit (compared on Apple Silicon), and is the default for VP9 (VideoToolbox: `-c:v vp9_videotoolbox`). `-c:v libvpx-vp9` in front of
  `-i` reads the transparency of WebM files (`yuva420p`), as in ffmpeg.
- **VP9 encoder** `libfffvp9`, also under the name `libvpx-vp9`: `-crf` with `-b:v 0`, `-b:v`, both, `-lossless`, two passes, `-deadline`, `-cpu-used`, `yuv420p`, `yuv420p10le`, and
  `yuva420p` for transparent WebM. Measurements and options are in [COMMAND-LINE.md](docs/COMMAND-LINE.md#vp9-encoding-libfffvp9).
- Matroska and WebM: transparency of VP9 is read and written. MP4: the level of a VP9 stream is computed from its size and rate where it was always 1.0.
- **libfffh264 on graphics** (titles, gradients, rendered films): 3 to 4 % fewer bits at equal SSIM with `veryfast` and `faster`, 1 to 2 % with `medium` and `slow` (mean of 33 clips, CRF 15–31), PSNR 0.5 to 3 % better.
  Camera clips: within 0.5 % by PSNR, 0.1 to 0.7 % better by SSIM (12 clips of four scenes). Processor instructions: within 2 % in the mean.
  Noise no longer starts a new scene (a film with grain had 8 intra pictures in 120, now 2, as from libx264); faint texture that stays on screen, such as paper, gets finer quantisers;
  the dither of gradients no finer ones than it is worth; `veryfast` and `faster` weigh the coefficients of noise. Streams differ from those of 1.3.0 from `superfast` on. What remains: [command line](docs/COMMAND-LINE.md).

## 1.3.0 — 2027-01-01

- **Apple ProRes in software, on every platform**: a decoder and the encoders `prores_ks`, `prores` and `prores_aw`, written from SMPTE RDD 36, for all profiles from
  Proxy to 4444 XQ, with alpha channel and with two fields. Commands such as `-c:v prores_ks -profile:v 4444 -vendor apl0 -pix_fmt yuva444p10le` work as with ffmpeg: same options,
  defaults, messages, tags and colour atoms.
  The decoder gives ffmpeg's samples bit for bit (compared on Apple Silicon). `prores_ks` writes files of at most ffmpeg's size, with a higher PSNR where they are not
  nearly lossless anyway.
- ProRes is decoded by it on macOS as well, no longer by VideoToolbox, which leaves out the alpha channel; `-hwaccel videotoolbox` or `-c:v prores_videotoolbox` still takes the hardware.
- Pixel formats `yuva422p12le` and `yuva444p12le`.
- MP4 and MOV: a `colr` atom is written when primaries, transfer and matrix are all known, as ffmpeg does; it took `-movflags write_colr` before.
- AVI takes ProRes; MXF files with ProRes name their profile.
- A video that goes **through RGB or gray and back** (`format=rgb24,format=yuv420p`, `colorchannelmixer`, `curves`, `hstack` with a PNG) keeps its colour matrix and range, as in ffmpeg.
  BT.709 and BT.2020 came back as BT.601 without a mark, up to 15 levels off in the colours tried; full range came back limited.
- With several inputs the first one that has a matrix decides, also when it is RGB made of YUV; `hstack`, `vstack`, `xstack` and `mix` no longer pass on primaries and transfer, as in ffmpeg.
- `scale`: `in_color_matrix` and `in_range` say how to read the input and no longer change what the output is marked as; `out_color_matrix` from RGB to RGB counts for the way back to YUV.
- Gray made of BT.709 or BT.2020 video has the values of ffmpeg, with BT.601 luma; so has a fill colour drawn on gray.
- `drawbox` and `drawgrid` draw on packed RGB in the exact colour; they went through YUV.
- FFV1, MPEG-1 and MPEG-2 video are written in limited range, as in ffmpeg. `-color_range tv` converts a full-range source.
- PNG: primaries and transfer are written and read (`cICP`, `sRGB`, `cHRM`, `gAMA`), so a screenshot of an HDR video says that it is one. Matroska: RGB video is marked as such.
- `-c:v libfffh264 -guided auto`: an H.264 source's motion vectors, partitions, references and picture types guide the encoder in a transcode without scaling. On 18 clips it took
  0.90 times the instructions with `medium` and 0.84 times with `slow` (medians), at 2 to 3 % fewer bits for the same quality; no gain in time with `veryfast`. Off by default.

## 1.2.0 — 2026-12-31

- `-c:v smart` **joins files**: a list for `-f concat` with `inpoint` and `outpoint` becomes one stream in which only the pictures at the cut points are coded anew, also when
  the files come from different encoders. Files of another picture size or format are refused before anything is written.
- `-c:v smart` takes **filters on a part of the time** (`-vf "drawbox=…:enable='between(t,5,8)'"`, `fade`): only the groups of pictures they reach into are coded anew.
- `-c:v smart`: `-ss`, `-t` and `-to` behind the input, or `-t` behind it with `-ss` in front, kept one picture too many when the start was not on a picture.
- `-c:v smart` takes `-bf 2`: B pictures in the parts coded anew, for about a fifth fewer bytes in them.
- MPEG-TS: an access unit delimiter that is not the first unit of an H.264 picture in the source is moved to the front, where a second one was added, and parameter sets go in front of a
  buffering period message that names them.
- `-f concat`: files whose H.264 or HEVC **parameter sets differ** decode correctly and can be copied into MP4, Matroska and MPEG-TS. The sets of each file go into its packets: for H.264
  as ffmpeg does it, for HEVC only where the files differ (ffmpeg's joined HEVC files decode wrongly behind the first file).
- MP4: when an Annex B stream changes its parameter sets, all sets stay in the samples. MPEG-TS: the sets repeated at keyframes are the ones in force, not those of the header.
- Filters with several video inputs convert the others to the **colour matrix** of the first, as ffmpeg does: an RGB logo on a BT.709 video was converted with BT.601.
- MP4: a damaged file with an extreme start time no longer overflows when its length is asked for.
- VideoToolbox decoding: pictures around the seams of a joined list could come out in the wrong order where the times of the files overlap (`inpoint`).

## 1.1.0 — 2026-12-31

- **Exact cuts at about the speed of a copy**: `-c:v smart` with `-ss` / `-to` / `-t` copies an H.264 stream bit for bit and encodes only the pictures
  between the start and the next keyframe, and the few at the end that need it. Cutting 5 minutes out of a 10-minute and a 60-minute 1080p file took 0.95 s and 0.91 s, where ffmpeg with libx264 (medium, CRF 18) took 223 s and 102 s.
  The pictures coded anew are not lossless: 46.5 dB PSNR on average and 41.3 dB for the worst picture over five camera clips.
- The H.264 decoder no longer loses pictures when a new sequence parameter set in the middle of a stream raises the reorder depth from zero.

## 1.0.0 — 2026-12-30

The first version called 1.0: the README's status section says where FFFmpeg is ahead of ffmpeg, level with it, behind it, and what is missing.

- **Low-latency HLS without a web server**: `-hls_part_time 0.2 -hls_serve :8080` gives the output out with the blocking reload that
  players need: hls.js about half a second and Shaka 0.2 seconds behind. `:8080` is for this machine only; `0.0.0.0:8080` lets others
  watch, without TLS and without a password.
- DASH: `bandwidth` in the last manifest is the average of the whole stream where the encoder declared no rate, as in ffmpeg; it was
  that of the first segment.
  With `-hls_playlist 1` the master playlist has the peak as `BANDWIDTH` and the average as `AVERAGE-BANDWIDTH`, as the HLS specification asks.
- **SRTP**: `srtp://` for `-f rtp` and `-f rtp_mpegts`, and `.sdp` inputs with `a=crypto`, with ffmpeg's options (`-srtp_out_suite`, `-srtp_out_params`, `-srtp_in_…`).
- **Serving RTSP players by multicast**: `-rtsp_flags listen -rtsp_transport udp_multicast` sends every packet once, however many watch.
- `rtp://` with B pictures: they leave when they are due to be shown at the earliest, so that receivers that go by the arrival of packets (GStreamer's
  `sdpdemux`) have the sound in its place. Our multicast input joins on the network where the server is.
- `extrastereo`, `stereowiden`, `stereotools`, `haas` and `avectorscope` take mono and surround sound, as in ffmpeg: it is converted to stereo for them.
- **MPEG-4 part 2 video is decoded** (Xvid, DivX, `mpeg4`; in AVI, MP4, Matroska and all other containers): Simple and Advanced Simple profile,
  with packed B pictures. The pictures are ffmpeg's; see the README for the exceptions. `fffprobe` shows profile, level, `quarter_sample`,
  `divx_packed` and the type of each picture.
- **Less memory for transcoding AV1**: decoded in software in front of an encoder that takes longer than the decoder, 1080p needs 45 to 50 MB less, at the
  same speed (on an Apple M5: to H.264 with VideoToolbox 171 instead of 217 MB, ffmpeg 176; with x264 `veryfast` 534 instead of 578, ffmpeg 532); with four CPUs on Linux it is 15 MB less.
- HE-AAC decoding: a damaged frame can no longer turn the samples after it into something that is not a number.
- **The built-in AAC encoder is better below 22 kHz**, where a block lasts up to 256 ms: it has temporal noise shaping now, keeps its noise out
  of the silence after a sound, and gives the narrow critical bands less noise than the wide ones. Fourteen sounds (voices, music, instruments,
  drums, wide stereo, tones, sweeps, castanets, noise) at 8, 11.025 and 16 kHz, one and two channels, 32 to 96 kb/s (298 settings), against
  ffmpeg's `aac` at the same bits: the noise-to-mask ratio is 4.2 dB lower on average (it was 1.6 higher). It is higher in 40 of them (it was in
  178), by up to 3.3 dB, but by up to 21 dB for castanets at 8 and 11 kHz. ffmpeg's plain signal-to-noise ratio is the higher one in 113. The CPU
  time is 1.7 to 1.8 times that of before, 0.18 to 0.28 times ffmpeg's. From 22.05 kHz up the streams are the same as before.
- The built-in AAC encoder's default bit rate below 44.1 kHz is no longer lowered with the sample rate (16 kHz mono had 41 kb/s): it is 69 kb/s for one
  channel and 128 for two, as in ffmpeg. Below 22 kHz that is a limit: no more is spent than brings the noise 12 dB below the masking thresholds, or
  than fills frames to 85 %. Speech and music then take 0.87 to 1.15 times the bits of ffmpeg's default, a plain tone a quarter to a third;
  two equal channels cost 1.1 to 1.2 times as much as one, 0.85 to 1.07 times ffmpeg's bits.
- **H.265 decoding on Ice Lake** (Xeon 8370C) takes 4 to 7 % less time: it no longer uses 512-bit registers, for which this processor lowers
  its clock. Two camera clips in 1080p with 8 and 10 bits, on three such machines with four CPUs, against ffmpeg: 1.09 to 1.19 times as fast on all
  cores, 1.00 to 1.07 times with one thread. Later processors keep them: they save up to 2 % on a Xeon 6975P-C and an EPYC 9V45 and up
  to 7 % on a Xeon 8573C, though on a Xeon 6973P-C they mostly cost 2 to 5 %.
- **FLAC with 32 bits** when `-strict -2` is given, as in ffmpeg: from 32-bit, floating-point and filtered sound. What has 24 bits stays at 24.
- **Encoders with a choice of sample formats get ffmpeg's**: behind a filter that works in floating point (`volume`, `loudnorm`, `acompressor`, …)
  FLAC, ALAC and TTA have 24 bits and WavPack floating point, also when the input had 16 bits; they had 16. `aformat=sample_fmts=…` counts, too.
- **`ultrafast` and `superfast` take less time on x86-64.** They look less closely where it seldom pays (partitions, intra modes, the
  look-ahead), and CAVLC, half samples, the scan and the reconstruction of 4x4 blocks are faster. With one thread of a Xeon
  6975P-C they take 14 and 8 % less CPU time than 0.8.0 in 4:2:0, 13 and 8 % in 4:2:2, 11 and 7 % in 4:4:4, 20 and 17 % in 4:2:0 with 10 bits; `veryfast` writes the same
  stream in 2 to 3 % less, with 10 bits 11 %. Against libx264 `superfast` takes 0.83 to 0.89 times as long there, `ultrafast` 1.22 to 1.35 times: that one is still behind.
  An EPYC 9V74 is less kind (elapsed time in 4:2:0, one thread and four): 1.04 and 0.96, 1.58 and 1.39. The price: against libx264 they save 32 and 14 % of the bits at equal PSNR instead of
  34 and 15 % (14 clips).
- The H.264 encoder writes the blocks of CAVLC in one piece and keeps fewer notes about each macroblock without CABAC: the same streams in 3 % less CPU time
  at `ultrafast` (up to 5 % on single clips; one thread, Xeon 8370C, 4:2:0), 1 to 2 % less at `superfast` and `veryfast`. Against libx264 that is 1.31, 0.93 and 0.78 times.
- **H.264 with 10 bits decodes in half the time on x86-64 with AVX2**: 0.54 times the time of before in 4:2:0 and 0.51 in 4:2:2, which is 0.84 and 0.85
  times ffmpeg's (one thread, Xeon 6973P-C). 4:2:2 with 8 bits takes 6 % less.

## 0.8.0 — 2026-12-30

- **The built-in H.264 encoder uses many cores better.** At a constant quality (`-crf`, `-qp`, without `-maxrate`) it codes several pictures at a
  time, each some rows behind the ones it refers to. On a Mac with 10 cores that had other work to do, three clips in 720p
  and 1080p took 0.68, 0.59 and 0.53 times the time they took before at `veryfast`, `superfast` and `ultrafast`; that is 0.51, 0.64 and 0.99
  times libx264's time (best of five runs, ten threads each). The stream is still the same for every number of threads. It is not the one of the version before.
- **It is faster on x86-64**: the macroblock code has an AVX2 version, and the 8x8 transform is vector code there, too. With one thread, 4:4:4 takes 7 to
  9 % less CPU time from `veryfast` to `medium` on an EPYC 7763 and an EPYC 9V74, 10 bits 3 to 4 % less on the latter.
  With four CPUs of an EPYC 9V45, 4:4:4 now takes 0.94, 0.86 and 0.84 times libx264's time at `veryfast`, `faster` and `medium` (1.08, 1.02 and 1.02 before).
- **At the same CRF, 4:2:2 and 4:4:4 files of synthetic pictures are larger than libx264's, and better**: see the README.
- **Correction to the README of 0.7.1**: it said that a synthetic pattern in 4:2:2 and 4:4:4 needs 16 and 43 % more bits than with libx264 at the
  same PSNR. The PSNR was taken from pictures that did not belong together; the larger files were 1.7 and 2.3 dB better.
- **DASH with low latency and to HTTP servers**: `-f dash https://…/o.mpd` sends segments and manifest (`-method`, `-headers`, …), with
  `-streaming 1` while they are made. New: `-ldash`, `-target_latency`, `-min_playback_rate`, `-max_playback_rate`, `-write_prft`,
  `-frag_type duration`, `-global_sidx`, `-mpd_profile dvb_dash`.
- DASH: with `-window_size` and `-use_timeline 0`, `startNumber` moved with the window, so that players looked for the wrong segments.
- **Low-Latency HLS**: `-hls_part_time 0.2` writes fMP4 segments in parts as well (`#EXT-X-PART`). ffmpeg has nothing like it.
- **WebVTT subtitles in HLS** (`sgroup` in `-var_stream_map`, `-hls_subtitle_path`), at the right time in players: ffmpeg's come up to
  1.4 seconds too early beside MPEG-TS segments.
- HLS: `-hls_segment_size`, `-hls_flags iframes_only` and `periodic_rekey`, `-hls_fmp4_init_resend`, `-cc_stream_map`, `-master_pl_publish_rate`.
  `-hls_start_number_source` had `datetime` and `epoch_us` the wrong way round when given as numbers.
- The MPEG-1/2 encoder begins its search with vectors scaled by the distance in time, and chroma has a say in the choice of the
  prediction. Where nothing near matches it also looks far up and down. A test pattern with `-q:v 4 -bf 2` was 3 % larger than
  ffmpeg's file with 0.24 dB less PSNR and is now 5 % smaller with the same PSNR.
- **Two passes for `mpeg1video` and `mpeg2video`** (`-pass 1`, `-pass 2`, `-passlogfile`, `-qcomp`). Five clips of 60 pictures and a
  film of 1060 at 1, 2 and 5 Mbit/s: the second pass is within 1.6 % of the size asked for wherever `-qmin` does not end the search, and
  where both files have the same size within 3 % (8 cases) ours has 0.46 dB more luma PSNR on average (−0.13 to +1.59).
- **ASF files can be written** (`.asf`, `.wmv`, `.wma`, `-f asf`, `-f asf_stream`), with tags, languages, chapters and the index, **and read**:
  every codec that is decoded in other containers, and Windows Media Video and Audio for copies.
- New sources: `allrgb`, `allyuv`, `haldclutsrc`, `colorchart`, `colorspectrum` and `zoneplate`, with ffmpeg's samples.
- PCM with 20 and 24 bits in program streams (DVD) is read; before, it was left out.
- MPEG-4 and MPEG-1 video with B pictures from a Matroska file keeps its order when it is copied to another container.
- Interlaced MPEG-2 without a known field order is coded bottom field first, as by ffmpeg.
- WMA in WAV files is read in packets of ffmpeg's size, and `ffprobe` shows ffmpeg's decoding times for MPEG-1, MPEG-2 and MPEG-4 in
  Matroska, and the picture types and field order of MPEG-1/2 frames.
- `creation_time` of the input is no longer copied to the output unless `-map_metadata` asks for it, as in ffmpeg.
- AVI files keep the codec tag of the input (`XVID`, `avc1`, `jpeg`, …) where it means the same codec there, as in ffmpeg.
- **Scaled and converted YUV and gray with 8 bits are ffmpeg's to the last bit on x86-64, too**, without `-sws_flags bitexact` on
  its side: ffmpeg rounds in a shorter way there, and now so do we (68 to 70 dB PSNR against it before). With `accurate_rnd` or `bitexact`
  in the flags of `scale` the result is the one of AArch64.
- **`scripts/bench.py` checks that every job is what its label says**: codec, rate, size, frames and channels of what it reads and of what
  both tools write, that nothing is copied where a transcode is claimed, and that neither tool uses the system's codecs unasked. A job
  that fails gets no ratio; `--audit` runs only the checks. Found and corrected besides the resampling: on a Mac with a hardware AV1
  decoder the AV1 job compared that with ffmpeg's software, and the frames compared for H.265 there were not those of the decoder that was
  timed; the PSNR of MJPEG and AV1 encodes (27 dB) compared pictures with their neighbours (it is 49 and 37 dB).
  Every job that writes raw video has a second row without the file (`-f null`), which leaves out the time of the disk, and the whole
  table needs less than 3 GB of disk at a time.
- `-c:a aac_at` without `-b:a` takes ffmpeg's default for every rate, channel count and profile: 128 kb/s, or the nearest AudioToolbox has (it was 64 for
  mono and 320 for 5.1). `-profile:a aac_he_v2` with one channel gives HE-AAC as in ffmpeg, instead of an error. Where nobody asked for `aac_at` the rate
  stays next to that of ffmpeg's `aac`, now below 32 kHz as well.
- WHIP and WHEP begin the DTLS handshake themselves if the server lets them: with 10 % of the packets lost, 1 of 200 connections took
  more than a second (39 before). `-whip_flags dtls_actpass` leaves it to the server.

## 0.7.1 — 2026-12-30

- WHIP: when the server begins the DTLS handshake, the first pictures could overtake our last message of it and were lost.
- **H.264 with 10 bits, without libx264**: `-c:v libx264 -pix_fmt yuv420p10le` (High 10) works with the built-in encoder `libfffh264`, in
  every preset. From `veryfast` to `slow` it needs 1 to 11 % fewer bits than libx264 with 10 bits at the same preset (PSNR, 14 clips
  at 640x360 and 960x540) and, in 720p and 1080p on four CPUs, 0.52 to 0.67 times its time on a Neoverse-N2 and 0.78 to 0.94 times on an EPYC 7763.
  A source with 10 bits is now encoded with 10 bits, as libx264 does; `-pix_fmt yuv420p` gives 8. WHIP outputs always get 8.
- **H.264 with 4:2:2 and 4:4:4, without libx264** (High 4:2:2 and High 4:4:4 Predictive, 8 and 10 bits): `-pix_fmt yuv422p`, `yuv444p` and
  their 10-bit forms work with `libfffh264` in every preset. A 4:2:2 source is now encoded as 4:2:2, and 4:4:4 and RGB sources (PNG and GIF
  pictures, some filters) as 4:4:4, as libx264 does; `-pix_fmt yuv420p` gives 4:2:0, which every player takes.
  From `veryfast` to `slow`, with four CPUs, 4:2:2 takes 0.61 to 0.78 times libx264's time on a Neoverse-N2 and 0.83 to 0.91 times on an EPYC 7763;
  4:4:4 takes 0.62 to 0.84 times on a Neoverse-N2, but 0.90 to 1.08 times on an EPYC 9V45.
- **Lossless H.264 without libx264**: `-qp 0`, and `-crf 0` with 8 bits, give back the source exactly, as with libx264. Before, they were the finest
  quantiser and a warning. With `-profile:v high` and the ones below it they are an error, as there.
- **The built-in H.264 decoder takes High 10, High 4:2:2 and High 4:4:4 Predictive**, with 4:0:0 to 4:4:4, RGB and lossless, progressive and
  interlaced, on every platform; before, only VideoToolbox on macOS decoded some of them. Bit-exact with ffmpeg on the conformance streams of the first two that were tested, and on streams of libx264 for the third.
  With 10 bits it takes 0.72 to 0.80 times ffmpeg's time on a Neoverse-N2 (all threads), but 1.2 to 1.4 times on an EPYC 7763.
- `libfffh264` with many threads codes more of the pictures at the same time from `faster` on: B pictures together with the picture
  after them, and the in-loop filter while the rest of the picture is still being decided. With ten threads (Apple M5, busy with other work)
  that took 2 to 9 % less time from `faster` to `slow`; with four it made no difference. The streams are the same as before.
- **MPEG-1 and MPEG-2 video are decoded and encoded faster**, with hand-written code for x86-64 (SSE2, AVX2) and AArch64. Against
  ffmpeg 8.0.1 on GitHub's runners with four CPUs, MPEG-2 in 1080p: on AArch64 (Neoverse-N2, V3) decoding is 1.71–2.34 times as fast
  on all cores and 1.27–1.55 times with one thread, on x86-64 (EPYC 7763 and 9V45, Xeon 6975P-C and 8573C) 1.34–1.81 and 1.24–1.49
  times. Encoding is 1.42–1.93 times as fast on all cores and 1.14–1.38 times with one thread on AArch64, 1.48–1.79 and 1.19–1.38 times
  on an EPYC 7763, 1.14–1.34 and 1.08–1.14 times on a Xeon 8573C. In 0.7.0 all of these were below 1.
- The MPEG-1/2 encoder begins its search with vectors scaled by the distance in time, and chroma has a say in the choice of the
  prediction. That helps where colours move that differ little in brightness: a test pattern with `-q:v 4 -bf 2` was 3 % larger than
  ffmpeg's file with 0.24 dB less PSNR and is now 2 % larger with 0.06 dB less.
- Damaged MPEG-1/2 streams give the same pictures with any number of threads.
- JPEG and MJPEG pictures are ffmpeg's to the last bit on x86-64, too, not only on AArch64.
- **H.265 decoding is faster again on x86-64**, with hand-written code for x86-64 (SSE4.1, AVX2, AVX-512) and AArch64. Two camera clips
  in 1080p, `fffmpeg` against ffmpeg 8.0 on GitHub's runners with four CPUs: on AArch64 (Neoverse-N2 and V3) 1.16–1.32 times
  as fast with 8 bits and one thread, 1.30–1.46 times on all cores, 1.77–1.98 times with 10 bits; on x86-64, against ffmpeg
  8.0.1, with one thread and 8 bits 1.17–1.22 times on an EPYC 7763, 1.21–1.24 on an EPYC 9V45, 1.20–1.22 on a Xeon 6975P-C and
  1.10–1.11 on a Xeon 8573C, with 10 bits 1.18–1.27, 1.18–1.32, 1.19–1.21 and 1.06–1.13 times. On all cores with 8 bits: 1.13–1.21
  times on the EPYC 7763, 1.27–1.28 on the 9V45, 1.08–1.12 on the Xeon 8573C.
- Decoded H.264, H.265 and AV1 pictures are handed on without a copy where the width allows it. H.264 with one thread takes
  about 1 % less time; on all cores there is no measurable difference. H.265 takes 1 to 9 % less time and up to 16 % less memory.
- **AC-3 and E-AC-3 on x86-64 are faster**: the transforms are written for SSE and AVX, the block decoder is compiled for AVX2 and BMI2
  as well. Five minutes of 5.1 against ffmpeg 8.0.1 on GitHub's runners with four CPUs (EPYC 7763, EPYC 9V74, Xeon 6973P-C, Xeon 8573C):
  AC-3 decodes 2.5 to 2.6 times as fast (2.0 to 2.2 before), with one thread 1.24 to 1.39 times (0.97 to 1.09 before). Encoding takes
  10 to 13 % less time. The samples are the same as before.
- **AC-3 5.1 to stereo at 16 kHz**, against ffmpeg 8.0.1: 1.9 to 2.2 times as fast on those four (1.6 to 1.8 before), 2.2 times on a
  Neoverse-V3 (1.6 before), where the channels are now resampled by several threads.
- Resampling in 16 bits (8-bit audio, or `internal_sample_fmt=s16p`) takes 31 to 46 % less time. All of it stays bit-identical to ffmpeg's.
- **Correction: the benchmark "44.1 → 48 kHz resample" did not resample.** Its input already had 48 kHz, so the figures of up to 4.9 times
  (20 times against ffmpeg 6.1.1) were those of a copy. Real ones, against ffmpeg 8.0.1: 1.9 to 2.0 times as fast on x86-64, 2.3 times on a
  Neoverse-V3, 2.7 times on a Neoverse-N2.
- **`scripts/bench.py` checks that every job is what its label says**: codec, rate, size, frames and channels of what it reads and of what
  both tools write, that nothing is copied where a transcode is claimed, and that neither tool uses the system's codecs unasked. A job
  that fails gets no ratio; `--audit` runs only the checks. Found and corrected besides the resampling: on a Mac with a hardware AV1
  decoder the AV1 job compared that with ffmpeg's software, and the frames compared for H.265 there were not those of the decoder that was
  timed; the PSNR of MJPEG and AV1 encodes (27 dB) compared pictures with their neighbours (it is 49 and 37 dB).
- `-c:a aac_at -b:a` encodes at a constant bit rate, ffmpeg's default (it was a constrained variable one, with files 7 % smaller).
- `-c:v libdav1d` before `-i` (and any other name of a library) takes the decoder in software; it could end up with VideoToolbox. The
  "Stream mapping" lines name the decoder that is used, `av1 (av1_videotoolbox)`, instead of always `native`.
- macOS: decoding on all cores takes less memory. H.264 in 1080p on ten cores needs 106, 63 and 105 MB for three camera clips (ffmpeg:
  112, 63 and 109 MB; 129, 75 and 133 MB before). `FFFMPEG_BLOCKS=off` in the environment goes back to the system's allocator,
  `FFFMPEG_BLOCKS=check` looks for memory errors.
- `fffprobe` on HEIC and AVIF: pictures in tiles are stream groups (`-show_stream_groups`, `nb_stream_groups`, and one line instead of
  one for every tile), and ICC profile, EXIF metadata, cropping and light level are listed as side data, as in ffprobe.
- `fffprobe` on AV1, in every container: profile, level, pixel format, colours, aspect ratio and `mime_codec_string`.
- `fffprobe`: `r_frame_rate` of raw H.264, H.265 and MPEG video is the rate that the stream names, whatever `-framerate` says; IVF files
  have a duration and a number of frames; `chroma_location` of H.264 without usability information is unspecified.

## 0.7.0 — 2026-12-29

- **MPEG-2 and MPEG-1 video encoder** (`-c:v mpeg2video`, `mpeg1video`): I, P and B pictures, 4:2:0 and 4:2:2, progressive and
  interlaced, `-q:v` or a bitrate (200 kbit/s by default, as in ffmpeg) with `-maxrate`, `-minrate` and `-bufsize`.
  **It is slower than ffmpeg's**, as is our decoder: on x86-64 (against ffmpeg 8.0.1) decoding runs at 0.26–0.49 and encoding at 0.27–0.41 times
  ffmpeg's speed, on AArch64 (against ffmpeg 6.1.1) at 0.39–0.87 and 0.35–0.71.
- **MPEG program streams** are read and written: `.mpg`, `.vob`, `-f mpeg` / `vob` / `dvd` / `svcd` / `vcd`, and
  `-target [pal-|ntsc-|film-]dvd` / `svcd` / `vcd`.
- MXF takes MPEG-2 video, and `.mxf`, `.mpg` and `.vob` get ffmpeg's default codecs.
- `ffprobe` shows profile, level, sample aspect ratio, field order and buffer size of MPEG-1 and MPEG-2 video.
- MPEG-TS files that begin in the last minute before the time stamps start over have negative times at first, as in ffmpeg.
- `yadif` and `bwdif` with `parity=auto` follow the field order of the picture.
- MP4, MOV and Matroska say in which order the fields of interlaced pictures come, and `ffprobe` shows it.
- **H.265 decoding is faster**, with hand-written code for x86-64 (SSE4.1, AVX2, AVX-512) and AArch64. Two camera clips
  in 1080p, `fffmpeg` against ffmpeg 8.0 on GitHub's runners with four CPUs: on AArch64 (Neoverse-N2 and V3) 1.16–1.32 times
  as fast with 8 bits and one thread, 1.30–1.46 times on all cores, 1.77–1.98 times with 10 bits; on x86-64 (EPYC 7763) a tie
  with 8 bits (1.03–1.06 times) and 1.07–1.16 times with 10 bits. The decoder alone on an Intel Xeon 6973P-C: 1.03–1.11 times
  with one thread, 1.09–1.13 times on all cores, for the same CPU time as ffmpeg.
- **H.265 with 4:0:0, 4:2:2 and 4:4:4 (also RGB), and with 12 bits**, with the tools of the range extensions. 35 of
  the 49 streams of the range extension conformance suite are bit-exact; the others (14 and 16 bits, extended precision) are
  refused with a message that says so, as is screen content.
- **HEIC and AVIF still pictures** are read: photos in tiles come out as one picture, turned, mirrored and cropped as the file
  says, with ffmpeg's samples. `-vf` works on them (ffmpeg refuses it on a picture in tiles). Where a file mirrors first and
  turns then, the picture is that of macOS and the standard; ffmpeg takes both for the same.
- **AV1 decoding is faster with several threads.** Up to full HD, four pictures are decoded at the same time with four threads,
  and up to six with more; it was two for four threads. A synthetic clip in 1080p, against ffmpeg 8.0.1 with dav1d on
  four CPUs: 1.31 times as fast on an Intel Xeon 8573C and 1.40 times on a Neoverse-V3 (a tie before, 0.98 and 0.97 times), with 112
  and 119 MB of memory (ffmpeg: 112 and 125 MB; 86 and 98 MB before). With one thread the library, rav1d, still takes 4 to 8 % longer than dav1d.
- Decoded H.264, H.265 and AV1 pictures are handed on without a copy where the width allows it. H.264 with one thread takes
  about 1 % less time; on all cores there is no measurable difference. H.265 takes 1 to 9 % less time and up to 16 % less memory.
  Against ffmpeg 8.0.1 on four CPUs, H.265 is now 1.05 to 1.12 times as fast with 8 bits and 1.09 to 1.17 times with 10 bits on an
  Intel Xeon 6975P-C, but no faster on a Xeon 8573C: 0.97 to 1.01 times with 8 bits, 1.00 to 1.08 times with 10 bits.
- FFV1 encoding with the range coder takes 2 to 4 % less time on a Neoverse-N2: 1.21 times as fast as ffmpeg 8.0.1 (1.17 before).
- `equalizer`, `highpass` and the other biquad filters work on both channels of a stereo stream at once: a chain of two of them
  and a compressor needs 7 to 14 % less CPU time.
- AVI: H.264 and H.265 with pictures out of order, copied from MP4 by ffmpeg, gives all frames in the right order with
  ffmpeg's time stamps (some were lost or came at the wrong time).
- `fffprobe`: `avg_frame_rate` of raw H.264, H.265 and MPEG video is 25/1 or what `-framerate` says, `field_order` of H.265 in
  FLV and AVI is unknown, and the average rate of AVI streams is that of the stream header, all as in ffprobe.
- The benchmark table for AArch64 is measured against ffmpeg 8.0.1; so far it was 6.1.1. The geometric mean over all jobs is
  2.17× (it was 2.92×).
- **`-`, named pipes, `tcp://`, `unix:` and `http://` outputs get every packet at once**, as with ffmpeg, not in blocks of 256 KB that
  reach a live reader seconds late. `-flush_packets 0` writes full blocks only, `-flush_packets 1` (or `-fflags +flush_packets`)
  flushes files, too.
- **RTSP output can serve players itself**: `-rtsp_flags listen -f rtsp rtsp://user:password@0.0.0.0:8554/live`. Several at once, over
  UDP and TCP, with or without a password.
- RTSP: a listening input asks for the user and password of its URL. AAC as MP4A-LATM is received, and sent with `-rtpflags latm`.
- `udp://`, `srt://`, `icecast://` and `-f rtp_mpegts` outputs send every packet at once, as ffmpeg does, instead of waiting for a full
  datagram: slow streams arrive 20 to 50 ms earlier.
- RTSP publishing: with B pictures the sound was late at servers that go by the arrival of packets (MediaMTX); pictures now leave with
  the sound of their time.
- WHIP: when the server reports losses, packets are sent again more than once and key pictures no longer leave in one burst.
- **WHIP: when the network has less room, the encoder makes fewer bits** (libx264, libfffh264, VideoToolbox), and goes up again
  afterwards. `-whip_flags rtx` sends lost packets again in a stream of their own.
  With `-c copy`, pictures are left out instead: those that no other one needs, or all up to the next key picture.
- **WHIP and WHEP through TURN servers** (UDP, TCP, TLS), for networks that let no UDP through: `-ice_server`, or those that the server
  names; `-ice_transport_policy relay` uses nothing else. Candidates that are found later are sent on (trickle ICE).
- **`-f whep -i https://server/live/whep`** watches a stream of a WebRTC server.
- FLV and RTMP input: streams that run for longer than 49.7 days, or 24.9 days when ffmpeg sends them, go on in the right order
  where their times begin anew; before, everything after that point was squeezed together.
- `-rtp_timestamp` for `rtp://`, RTSP and WHIP outputs: the RTP time at the beginning.
- `-c copy` takes 8 to 28 % less time where the disk is not the limit: packets go to the muxer in groups.
- `overlay` of pictures without transparency is several times as fast (they were converted with floating-point numbers on the
  way), and `blend`, `xfade`, `ssim`, `psnr` and `lut2` are faster with small pictures.
- **`libfffh264` is faster from `fast` on, for no more bits**, above all with several threads. Encoding a 1080p test pattern with `medium`
  took longer than with libx264 on x86-64 with four CPUs (0.93 times its speed on a Xeon 6975P-C); it is now 1.18 times
  as fast there, 1.16 times on a Xeon 8573C, 1.13 to 1.20 times on three EPYC processors and 1.40 to 1.49 times on AArch64. The motion search gives up sooner where nothing is to be gained, and
  more macroblock rows run beside each other. With one thread `medium` and `slow` take about 7 % less time than before. At equal PSNR `fast` needs 5 % fewer bits than
  libx264 (4 % before), `slower` 14 % (13 %), `medium` and `slow` as before.
- `libfffh264 -tune psnr`: `medium` takes about 10 % less time and needs as many bits as libx264 with the same tune; it still takes 1.22 to 1.29 times as long
  as that one.
- `libfffh264` with a constant bitrate: after a scene change pictures no longer take bits that later ones in the buffer need. With a
  buffer of 1 to 2 s it needs 28 to 31 % fewer bits than libx264 at equal PSNR in a test with scene changes, and its worst picture is 0.7 to 1.4 dB better.
- `xfade=fade` takes about 40 % less processor time on x86-64 with AVX2; `blend` has AVX2 rows, too.
- The benchmark deletes the output of a run before the next one. Three jobs with raw video wrote over each other's file, and `blend`
  and `xfade` waited most of the time for the disk, for ffmpeg and FFFmpeg alike.
- **`libfffh264` for live streaming**: `-nal-hrd cbr` / `vbr` writes the buffer parameters and picture times into the stream, with
  filler data at a constant bitrate; `-intra-refresh 1` replaces key pictures by a moving column of intra blocks. With small buffers
  the quantiser follows the size of a picture row by row, and a picture that does not fit even with the coarsest one loses residual
  rather than be late. At equal PSNR and the same buffer `veryfast` needs 12 % fewer bits than libx264 at a constant rate, 4 % fewer
  with `-tune zerolatency` and a buffer of half a second.
- **`libfffh264` from `fast` on needs fewer bits**: better choice of levels, modes and motion (chroma counts in the search from `medium`
  on; `chroma-me`). At equal PSNR `medium` now needs 9 % fewer bits than libx264's (4 % before), `slow` 12 % (6 %), `slower` 13 % and
  `veryslow` 13 % (10 and 9 %), `fast` 4 % (3 %). With `-tune psnr` on both sides `medium` is level (7 % behind before), with `-tune ssim`
  2 % ahead (6 % behind before); these two search longer than the default. **It takes more time** than before, `medium` and `slow` about 13 to
  20 %, `slower` 5 to 10 %, `fast` 11 to 13 %, and still less than libx264: `medium` and `slow` 0.90–0.97 times as long on x86-64 with one
  thread, `slower` 0.90–0.99, and 0.62–0.71 on arm64.
- **`libx264`: the translation of options into x264's parameters is written anew**, from x264's API, ffmpeg's documentation and the
  parameter string x264 leaves in every stream; a test compares more than 300 command lines with ffmpeg 8, byte for byte. What was
  different from ffmpeg and no longer is: `-cmp sad`; interlaced pictures are coded bottom field first unless marked otherwise (and
  `-top` works); `-me_method` counts in a first pass, and of `-me_method` and `-motion-est` the later one; `x264opts` are not
  undone by the first pass; the same parameter in `x264opts` / `x264-params` and as option (`crf`, `crf_max`, `maxrate` with
  `bufsize`, aspect ratio); quoting in `x264-params`; sample aspect ratios with large terms; `-chroma_sample_location` is written
  into the stream; `-rc_init_occupancy 0`; values out of range are refused; `-pass 2` with `-crf` or `-qp` is refused; `gray10le`.
  The spellings with underscore (`-aq_mode`, `-psy_rd`, ...), which ffmpeg does not know, are gone.
- `-tune psnr` with `libfffh264`: CRF is on libx264's scale within 0.2 dB, as with `-tune ssim`.
- **MXF** (`.mxf`, operational pattern 1a) is read and written: H.264 by stream copy with `pcm_s16le` or `pcm_s24le`, frame
  wrapped, with an index table, timecode and metadata as in ffmpeg's files.
- GIF: `-global_palette 0` and `-gifimage 1`.
- `palettegen` chooses ffmpeg's colours (OkLab, the same boxes) and `paletteuse` its dither: pixels without dither and with `bayer` are
  ffmpeg's but for a few ties. `stats_mode=diff` counts the pixels ffmpeg counts.
- Conversion and scaling to `yuv420p16le`, `yuv422p16le`, `yuv444p16le` and `gray16le` give swscale's samples (chroma made from RGB was
  up to a few thousand of 65535 off).
- `scale,split[a][b];[a]palettegen[p];[b][p]paletteuse`, the usual way to a good GIF: the scaler makes RGB at once, as in ffmpeg,
  instead of 4:2:0 on the way (37.7 dB instead of 30.1 on a test clip).
- `noise`, `gblur` and `cas` work with 16 bits on deep pictures. `vibrance` rounds as ffmpeg's does (up to 38 % of the samples
  were off by one), and `gblur` and `cas` have its last bit too.
- `gradients`: the types `circular`, `spiral` and `square` have ffmpeg's shape. `rgbtestsrc=complement=1`. `mandelbrot` colours
  and scales like ffmpeg's. Sources refuse options they do not know.

## 0.6.1 — 2026-12-29

- **H.265 decoding no longer panics when a stream changes its picture size** while several threads decode: a
  picture of the old size, let go by a thread at the wrong moment, could be taken for the new size.
- **Packets of several inputs lie in the right order in the file.** With picture and sound from two files (`-i video -i audio`),
  encoded or copied, the sound could be written up to 30 s and more ahead of the picture in every format (MP4, Matroska,
  MPEG-TS, FLV, ...), which makes players that cannot jump about in the file stall or stay silent. Inputs that are ahead now
  wait. All versions up to 0.6.0 do this with inputs of more than about ten seconds; files made from one input are not
  affected. `-map 0 -c copy -max_interleave_delta 0` puts such a file right (MP4, Matroska and FLV; not MPEG-TS, which has
  to be made again).
- `-max_interleave_delta`, `-max_muxing_queue_size` and `-muxing_queue_data_threshold` work.
- **Change of default: JPEG and MJPEG come out at ffmpeg's size when no quality is given** (0.97 to 1.03 times on the test clips;
  before, 1.5 times for a picture and 3.4 times for a video, at higher quality). As in ffmpeg the encoder then aims at 200 kbit/s
  or `-b:v`, between `-qmin` and `-qmax`; most videos end at the coarsest quantiser. **Give `-q:v 2` to `-q:v 5` for good
  quality**; files made with `-q:v` have not changed.
- **Change of default: `h264_videotoolbox` and `hevc_videotoolbox` without options do what ffmpeg's do**: VideoToolbox chooses the
  bit rate, a key frame every 12 pictures, no B pictures (before: constant quality, 250, B pictures). `-c:v libx265` and
  `-c:v hevc` keep constant quality.
- `libsvtav1` on macOS: no more crash at the end of an encode ("Semaphore object deallocated while in use", a fault of SVT-AV1
  that also ends ffmpeg now and then). On every system an encoder dropped after an error now lets the library finish first.
- **GIF files are ffmpeg's by default**: the same decoded pictures (its fixed palette, ordered dither or error diffusion, whichever
  ffmpeg takes for the input) and the same size within 0.1 %. Before, every picture got a palette of its own, and files were
  1.5 to 2.6 times as large as ffmpeg's. `-gifflags` works. For a palette made for the pictures use `palettegen` and
  `paletteuse`, as with ffmpeg.
- APNG: only the rectangle that changed is written (a third of the size for a test pattern of which a part moves), and `-plays`
  is 1 unless given, as in ffmpeg; animations used to repeat for ever.
- TIFF: PackBits is the default, YUV pictures are stored as YUV (before: uncompressed RGB, twice ffmpeg's size), `-compression_algo
  lzw`, `-dpi`, palettes, the pixel aspect ratio; YCbCr files are read.
- FFV1 reads and writes `gray10le`, `gray12le`, `yuva420p10le`, `yuva422p10le`, `yuva444p10le`, `gbrp10le`, `gbrp12le`,
  `gbrap10le` and `gbrap12le`; such files were refused.
- Pixel formats `rgb8` and `bgr8`, with ffmpeg's dithers; `format=pal8` gives ffmpeg's palette and pixels.
- `colorkey` and `colorhold` work with 16 bits on deep pictures, as ffmpeg's do.
- RGB to `gray16le` and `yuv444p16le` gives ffmpeg's samples (they were up to 246 too low), and `framerate` with 10 and 12 bits
  those of ffmpeg's `framerate` (up to 4 off).
- **An H.265 / HEVC decoder in pure Rust** (`hevc`): Main and Main 10, on every platform. Until now H.265 was decoded only
  on macOS, by the system. All 147 streams of the JCT-VC conformance suite for version 1 are bit-exact. It decodes
  several pictures at a time. Two camera clips in 1080p with 8 and 10 bits, four CPUs: 1.22–1.76 times as fast as ffmpeg
  6.1 on arm64 (Neoverse-N2), 0.92–0.99 times as fast as ffmpeg 8.0 on x86-64 (EPYC 9V45), where one thread reaches
  0.81–0.92. macOS goes on using the hardware; `-c:v hevc` before `-i` picks this decoder.
- AAC whose channels are described by a program config element (channel configuration 0: `quad`, `3.0(back)`, …) opens
  from ADTS and MPEG-TS, and is written there from MP4 as ffmpeg writes it; `ffprobe` names such layouts as ffmpeg does.
- `-bsf`: `noise`, `setts`, `dump_extra`, `remove_extra`, `filter_units` and `chomp` are applied, and `h264_mp4toannexb` /
  `hevc_mp4toannexb` also when the output is a checksum. Other filters of ffmpeg's are refused; so far they left a
  warning and an unfiltered file. An unknown filter or option ends with ffmpeg's message and exit status.
- An x86-64 build from source includes the assembly of rav1e and rav1d, as the released binaries do, and needs `nasm`;
  without it the build stops and says how to go on (AV1 decoded three times slower in such builds, and nothing said so).

## 0.6.0 — 2026-12-29

- `libfffh264 -preset slow` takes 10 % less time (0.79 times as long as libx264's on x86-64, 0.59 on arm64, one thread; it
  was 0.88 and 0.65), for 0.4 % more bits at equal PSNR. A crowd scene takes as long as with libx264 (it was 1.13–1.16).
- `libfffh264 -preset slower` needs 0.7 % fewer bits at equal PSNR in 1 % more time, `veryslow` 1.4 % fewer in 13 % more: 10 %
  and 9 % fewer than libx264's, in 0.86–0.89 and 0.63–0.64 times its time on x86-64.
- `libfffh264 -preset ultrafast` takes 8 % less time on x86-64 and arm64, for 0.3 points of its advantage: 37 % fewer bits
  than libx264's `ultrafast`, which is still faster on x86-64 (1.65–1.68 times as long with one thread; it was 1.80–1.83).
- `libfffh264` uses fewer B pictures in fades where that predicts better (`faster` and slower): 1 % fewer bits on average on
  five such clips with `medium`, from 5 % fewer to 2 % more.
- `-tune ssim` with `libfffh264`: CRF is on libx264's scale (it came out 0.4 dB lower on average).
- `scripts/bench.py --encoder --only slower,veryslow` times the slowest presets, too.
- **`rtsp://` and `rtsps://` input**, in pure Rust: H.264, H.265, AAC, Opus and G.711 over UDP or TCP, with
  authentication, reordering and the sender's clock; also by multicast, through an HTTP tunnel, and as a listener that a
  sender publishes to (`-listen_timeout 60`, `-rtsp_flags listen`).
- **RTSP output** (`-f rtsp rtsp://server/live`) and **RTP** without a server: `-f rtp rtp://host:port` with `-sdp_file`,
  `.sdp` files as inputs, and `-f rtp_mpegts`.
- **WHIP output** (`-f whip https://server/live/whip`): H.264 and Opus to a WebRTC server, in pure Rust apart from `ring`,
  which TLS uses already. Key pictures when the server asks for them, lost packets again, `-reconnect 1`.
- `h264_videotoolbox` and `hevc_videotoolbox` heed `-force_key_frames` (it was ignored).
- **Icecast output**: `-f mp3 icecast://source:password@host:8000/live.mp3`.
- `srt://` as receiver decrypts every packet with the key of its time, for senders that change keys too early on a bad
  network (0.5.0 and libsrt with a small `kmrefreshrate`).
- `rtmp://` and `udp://` on Windows no longer go on with a socket after a timed out call, which the system does not
  allow.
- Values of `password=`, `passwd=` and `pwd=` are masked in all output, as in the addresses of some cameras.
- Opus 5.1 decoding on x86-64 needs about 30 % less CPU time, as much as ffmpeg 6.1 on four cores (in 0.5.1 1.35 to 1.5
  times that of ffmpeg 8), and is 2.6 to 2.7 times as fast there (1.8 to 2.0 before); on one thread 1.15 to 1.2 times as
  fast (0.8 before). On four cores it needs 53 to 56 MB, no more than ffmpeg (57 to 58).
- WAV → Opus is 1.6 to 1.75 times as fast as ffmpeg with libopus on x86-64 (1.35 to 1.45 before), with the same bitstream as
  before. opus-pure is now part of the repository, with our changes (`crates/opus-pure`).
- Encoders for E-AC-3, WavPack, G.722 and SBC (the last two write ffmpeg's bytes), decoders for WavPack, G.722 and SBC, and
  their file formats. TTA in Matroska, read and written.
- **Filters with 10 and 12 bits per sample.** The blur, colour, deinterlace, field, keying, denoise and analysis filters keep
  `yuv420p10le` and its relatives, where they went through 8 bits before; `overlay` composes in 10 bits
  (`format=yuv420p10`, `yuv422p10`, `yuv444p10`, `auto`), and `psnr`, `ssim` and `identity` measure all bits.
- Pixel formats `yuva420p10le`, `yuva422p10le`, `yuva444p10le`, `gray10le`, `gray12le`, `gbrp10le`, `gbrp12le`, `gbrap10le`
  and `gbrap12le`, with the scaler and the conversions to and from the others.
- The filters `colorspace`, `deband`, `hqx`, `xbr`, `super2xsai`, `photosensitivity`, `random`, `replaygain`, `drmeter`,
  `speechnorm`, `deesser`, `asubboost` and `anlmdn`.
- `-enc_time_base demux`, `filter`, `-1` and `-2`: `-1` was taken for a time base and left a file with one picture.
- MP3 files of different sample rates put one behind the other are read to the end; only the first one was heard.
- `-seek2any` for Matroska and WebM. Font sizes in `mov_text` are read and written.
- `swapuv` on RGB pictures works on their chroma (it swapped blue and red), blend expressions and modes per component work on
  RGB pictures, and `siti`, `signalstats` and ten other filters take gray pictures with their full range, as ffmpeg's do.
- `rotate=ow=rotw(…)` gives ffmpeg's size where it is odd.
- PNG files are compressed by a deflate encoder of our own: 2.2 to 2.5 times as fast as ffmpeg on synthetic pictures
  (1.45 to 1.55 before), 2.1 to 2.2 times on camera pictures on x86-64 (1.7 before). Sizes change by −2 to +1 %.
- GIF encoding on x86-64: 1.3 to 1.8 times as fast as ffmpeg (1.0 to 1.25 before), same files. `gblur` there needs 5 to
  8 % less CPU time.
- Linux on AArch64: `lut3d`, `drawbox` with transparency and `xfade` (`fade`, `dissolve`, `zoomin`) now give the bits of
  ffmpeg as GCC builds it there. We rounded as Apple's compiler does (a fused multiply-add), which is right only on macOS.
- HE-AAC v2 decoding uses more than one core for the synthesis: on four cores 1.8 to 2.05 times as fast as ffmpeg 6.1 on
  x86-64 (1.5 to 1.7 before) and 2.8 to 2.95 times on AArch64 (2.1 to 2.2 before). It needs more CPU time for that, still
  less than ffmpeg. One thread is as fast as before.
- Raw video and y4m are read into the planes of the picture and written from them without a copy in between: `hstack` and
  `vstack` need 7 to 29 % less CPU time, 720p → 1080p into a y4m file 5 to 14 % less, and that with 30 to 38 % less memory.
- PNG encoding needs 70 to 76 MB for 1080p on four cores (97 to 100 before; ffmpeg 6.1: 113 to 259).

## 0.5.1 — 2026-12-28

- `libfffh264` codes fades and flashes with explicit weighted prediction in P pictures, from `superfast` on (`-weightp 0`
  turns it off). Five clips with fades, a cross-fade and flashes need 15 to 16 % fewer bits at equal PSNR; an animated
  film with fades went from 12 % more bits than libx264's `medium` to 1 % more. Other clips are as before.
- `libfffh264 -preset slow` takes about a fifth less time on clips with much motion and needs as many bits as before
  on average; on x86-64 it now takes 0.85–0.91 times as long as libx264's (it was 1.01–1.08). `faster` also takes 7 % less
  time on such clips, for 0.2 % more bits.
- `libfffh264 -preset ultrafast` and `superfast`: better motion search and skip decisions, cheaper intra decisions and a
  steadier quantiser. On x86-64 `ultrafast` now takes 0.96–1.04 times as long as OpenH264 with one thread and 0.81–0.86 times with
  all of four, `superfast` 1.06–1.14 and 0.85–0.90 times (0.4.0, in earlier runs on such machines: 1.35 and 1.04, 1.81 and 1.40).
  `ultrafast` needs 6 % fewer bits at equal PSNR than before and is still a Constrained Baseline stream: 9 % more bits
  than OpenH264, which uses CABAC (it was 17 %), and 37 % fewer than libx264's `ultrafast` (15 clips). `superfast` needs
  about 1 % more bits than before, 16 % fewer than OpenH264 and 12 % fewer than libx264's.
- `libfffh264 -preset veryfast` to `medium` are faster once more: on x86-64 `veryfast` takes 0.84–0.90 times as long as
  libx264's, `medium` 0.79–0.82 times.
- `libfffh264 -tune zerolatency` hands out every picture at once with several threads, too; it was one picture late.
- Fixed: `libfffh264 -subq 0` with `-preset slow` and slower wrote streams that decoders show with growing errors.
- `scripts/bench.py --encoder` times the native H.264 encoder preset by preset against libx264 and OpenH264.
- H.264 decoding needs 5–7 % less time on camera pictures: less work to set up inter macroblocks and to find the
  edges that the deblocking filter changes, and Cb and Cr filtered together. The decoder alone, one thread / all cores,
  same five clips: Intel Xeon 6975P-C 1.23 / 1.23 times as fast as ffmpeg 8 (1.17 / 1.18 before), EPYC 9V74 1.26 / 1.30
  (1.20 / 1.24), EPYC 7763 1.24 / 1.25 (1.16 / 1.17); Neoverse-N2 1.55 / 1.73 times as fast as ffmpeg 6.1 (1.46 / 1.64).
  Rush hour, the slowest clip on x86-64, is 8–11 % faster on one thread.
- H.264 decoding with many threads needs less memory: 131 MB instead of 145 MB at 1080p on ten cores (ffmpeg: 112 MB).
- `overlay` picks its working format as ffmpeg does (`format=auto`, `rgb`, …) and gives the same samples, on a main picture with
  an alpha channel, too. The conversions between formats with alpha are swscale's.
- `scale` obeys its flags (`bilinear`, `accurate_rnd`, …) when only the pixel format changes. RGB made of YUV that is scaled
  back to YUV has limited range again (it was written as full range), and `out_range` and `out_color_matrix` count for RGB input.
- `alimiter` gives ffmpeg's samples.
- The `r_frame_rate` guess on irregular time stamps is ffmpeg's in nearly all cases (it showed the clock of the file).
- `libx264` gets the exact times with `-enc_time_base` or without a known frame rate: the decode times ran at a constant rate.
- `-t 0` and other empty outputs hold no audio frame and work with `libopus` at 44.1 kHz; `-fps_mode drop`; the first of several
  `-vsync` counts where the later ones are numbers; formats without an encoder (`amr`, `gsm`) give ffmpeg's message and status.
- **The rotation of phone videos counts in `-filter_complex` too** (they were filtered as stored). `-display_hflip` and
  `-display_vflip`, any angle for `-display_rotation`, and mirrored pictures in MP4 and Matroska files, read and written.
- A stream may change on the way: pictures of another size, sound of another rate or number of channels (AAC in ADTS and MPEG-TS,
  AC-3). The filters start anew and the output stays as it began, as in ffmpeg. Such pictures were an error, and raw `.aac` and
  `.ac3` files ended at the change; in MPEG-TS the sound went on at the wrong pitch. `-noautoscale`, `-reinit_filter 0`.
- `-isync`, `-frame_drop_threshold`, `-debug_ts`; streams of unknown type in MPEG-TS stop a `-map` that names them unless
  `-copy_unknown` or `-ignore_unknown` is given; `-sdp_file` without an RTP output is an error.
- `-itsscale` counts from the start of the file, and `-copyts -start_at_zero` from the first of the streams that are used.
- `fffprobe -safe 0` no longer complains about "Unsafe file name".
- The filters `identity`, `entropy`, `siti` and `bitplanenoise`; VOC files and True Audio (`tta`), read and written.
- `-seek2any` for MP4 and MOV. The last frame of an MP3 or MP2 file that was cut off is decoded as far as it goes.
- `srt://`: rendezvous (`mode=rendezvous`), AES-GCM (`cryptomode=gcm`), several receivers at once from one listener
  (`max_callers`); `sndbuf` and `lossmaxttl` do what they say; everything arrives before a sender hangs up, however
  much the network loses. A sender with a small `kmrefreshrate` on a bad network no longer changes keys too early,
  which made the receiver decrypt repeated packets with the wrong one (wrong data in 0.5.0). Sending without `-re`
  no longer leaves too little time to repeat a lost packet. On Windows SRT sockets no longer use timeouts.
- Transcoding files needs less memory (6–14 % on four-core servers with libx264): the queues of pictures between the stages
  start short and only grow when a stage runs late, and the H.264 decoder keeps a smaller lead while the encoder has
  pictures waiting.

## 0.5.0 — 2026-12-28

- `libfffh264` is faster from `veryfast` to `medium`: motion search kernels that compare several positions at once,
  picture type decisions on a thread of their own, and partitions, Intra 4x4 and skip only tried where they can pay.
  At the same preset it needs as few bits as before (`veryfast` 0.4 % more, `faster` and `medium` slightly fewer);
  `fast` now optimises the quantisation and needs 2.7 % fewer. CRF keeps its scale. On x86-64, too, these presets
  now take less time than libx264's on average (`veryfast` 0.89–0.94 times). `veryfast` looks 20 pictures ahead
  (it was 10) and no longer decides where B pictures pay (`-b_strategy 1` brings that back). The streams of these four
  presets differ from those of 0.4.0.
- **Stream keys and passwords are no longer printed.** Messages, reports and `fffprobe` show `***` for the key and
  the query of `rtmp(s)://` URLs and for user names and passwords in any URL.
- Live output can reconnect: `-reconnect 1` on `rtmp(s)://` outputs, or ffmpeg's `fifo` muxer (`-f fifo
  -attempt_recovery 1 …`), which is new, also for the outputs of `tee` (`use_fifo`, `fifo_options`).
  `-reconnect 1` retries network errors without end, but stops with an error when the server refuses the stream:
  at once for wrong credentials or an unknown application, after five refusals in a row when the server only hangs up.
- **`srt://` input and output**, caller and listener, in pure Rust: retransmission, latency, passphrase with AES-128 to
  256 and key changes, stream ids, ffmpeg's options. No rendezvous mode, bonding, FEC or file mode (see the README).
- `rtmp://user:password@host/…`: the `adobe` and `llnw` authentication schemes.
- Transcoding H.264 needs less memory: planes are recycled between decoder and encoder. Live streams (`rtmp(s)://`
  outputs, `-re`) also keep fewer pictures in queues, and decode on half of the cores when the pictures go straight
  to libx264.
- **On macOS, too, H.264 without `-c:v` is encoded in software** in builds without libx264 (by `libfffh264` at
  CRF 23, `medium`), as ffmpeg does and as on the other platforms. This costs far more CPU time than the hardware
  encoder that was used before; `-c:v h264_videotoolbox` selects that one.
- 32 more filters: `acrusher`, `aeval`, `amultiply`, `apulsator`, `ashowinfo`, `crossfeed`, `earwax`,
  `sidechaincompress`, `sidechaingate`; `amplify`, `atadenoise`, `cas`, `colorhold`, `decimate`, `deflicker`, `displace`,
  `epx`, `fieldorder`, `framepack`, `lut2`, `mix`, `perspective`, `pixelize`, `scroll`, `setfield`, `setparams`,
  `setrange`, `streamselect`, `telecine`, `tinterlace`, `untile`, `vibrance`. Their 8-bit output is ffmpeg's sample for
  sample, except where the README says otherwise.
- Raw PCM in 24 and 32 bits, `-seek_timestamp`, `-write_bext` and the broadcast chunk of WAV files, the skipped samples in
  `framehash` / `framemd5` / `framecrc`, the encoder delay in MP3 files copied from a list.
- A list of files (`-f concat`) that is decoded starts every file at the right sample, and the last picture of a list of
  images or of an AVI file lasts as long as in ffmpeg. A filter graph that lets no picture through gives a file with a
  header instead of an empty one.
- `noformat=yuv420p`, `join` with a layout, `interleave`, `separatefields` and `tile=overlap` give ffmpeg's formats, times and
  rates; an encoder gets the RGB format that the last filter could have worked in.
- The compatibility corpus has 703 more commands (`corpus-r3.txt`).
- `-f md5`, `-f hash` and `-f streamhash` keep the frames of a variable-rate input as they are, as in ffmpeg (0.4.0 made the
  rate constant and could add a frame). `-vsync` applies to all outputs wherever it stands; `-fps_mode` no longer takes numbers.
- `-output_ts_offset` works (it was ignored); an explicit `-avoid_negative_ts` moves Matroska output by the decode
  times, the `duration` of FLV counts from the first packet, and `ffprobe` shows the length of an MP4 whose
  streams begin apart from the first start to the last end, all as in ffmpeg.
- Opus decoding runs on several cores. Every join is checked: where two decoders do not agree bit for bit, the
  stretch is decoded again in sequence. Five minutes of stereo on four-core CI machines: 2.3–2.6 times as fast
  as ffmpeg on x86-64 and 4.6–4.9 times on AArch64 (it was about level); 5.1: 1.7–1.9 and 3.3–3.4 times, with
  7–56 % more processor time than ffmpeg.
- H.264 decoding: runs of skipped macroblocks without motion are decoded as one, and deblocking leaves out
  macroblocks that cannot need it earlier. On the benchmark clip (a test pattern in which most of the picture stands
  still) 25 % faster than before on one thread and 24 % on all cores of an EPYC 7763: 1.45 and 1.52 times as fast as
  ffmpeg 8 (1.15 and 1.23 before); Neoverse-V3: 1.78 and 1.95 times as fast as ffmpeg 6.1 (1.52 and 1.71 before). Where
  the whole picture moves the gain is 4–5 % on one thread and 3–4 % on all cores: 1.06 and 1.23 times as fast as ffmpeg
  on that x86-64 machine.
- H.264 decoding on all cores works on a quarter more pictures than there are cores (at least one more) when
  `-threads` is not given, so that pictures waiting for their references leave no core idle. Geometric mean over
  five clips of camera pictures on four-core CI machines: 1.21 times as fast as ffmpeg 8 on an EPYC 9V74 (0.98
  before), 1.28–1.30 on EPYC 9V45 (1.03–1.07) and 1.64 times as fast as ffmpeg 6.1 on a Neoverse-N2 (1.31). An Intel
  Xeon 6975P-C now reaches 1.16.
- The benchmark decodes H.264 clips of camera pictures as well; the clip it used so far is labelled as what it is,
  a test pattern in which most of the picture stands still.
- A native Vorbis decoder replaces the Symphonia and lewton bridges, which remain for floor type 0 (encoders older
  than Vorbis 1.0). 5.1 on four-core CI machines: 2.3 times as fast as ffmpeg on x86-64 and 5.1 times on
  AArch64, with about two thirds of its processor time (the bridge used 1.5–2 times as much as ffmpeg).
- MP4: the media duration of irregular frame times with B pictures and the timecode track's duration are ffmpeg's.
- Scaler and pixel formats, same results as before, sample for sample (against 0.4.0, 1080p on four-core CI machines):
  - scaling 10-bit video on x86-64 takes 38 to 53 % less CPU time, and less wall time than ffmpeg, which was ahead before;
  - 10 to 8 bits on AArch64 takes 59 to 63 % less CPU time and 50 to 58 % of ffmpeg's wall time (it took two to
    three times as long);
  - YUV to RGB at 1080p uses several threads: 33 to 57 % less wall time;
  - on x86-64, bicubic and Lanczos downscaling takes 2 to 15 % less CPU time; scaled RGB output 7 to 15 % less everywhere.

## 0.4.0 — 2026-12-27

- `libfffh264` (the H.264 encoder of builds without libx264, including `-c:v libx264` there):
  - `-crf` is on libx264's scale: at the same preset and CRF the mean PSNR over 15 clips is within 0.05 dB of
    libx264's, with a standard deviation of 0.33–0.41 dB between clips (0.6–0.8 dB for the two fastest presets).
  - **The default preset is `medium`**, as with libx264; it was `veryfast`, which takes
    about half the time.
  - Better compression: B pictures as references, weighted biprediction, partitions in B pictures,
    rate-distortion optimised quantisation from `medium` on. `medium` needs 2.8 % fewer bits than libx264's
    `medium` at equal PSNR and at equal SSIM, `veryfast` 6 % fewer than libx264's (15 clips).
  - Two passes: `-pass 1` / `-pass 2` with `-passlogfile`.
  - `-maxrate` / `-bufsize`: the buffer never runs empty, and a constant bitrate is met within 2 % on a 60 s test
    clip unless the buffer is much shorter than a second.
  - `ultrafast` writes a Constrained Baseline stream without B pictures, as libx264's does. It needs a third
    fewer bits than libx264's, but about a quarter more than OpenH264 (it needed 15 % fewer before): use
    `superfast` for that place. Gray input is coded as full-range 4:2:0.
- `h264_videotoolbox` / `hevc_videotoolbox`: with B pictures and a variable frame rate the first decode times
  are as far apart as the pictures, so the duration and frame rate of the file are right; the
  BT.601 matrix of PAL video is signalled.
- MP4: the duration of a variable frame rate track with B pictures is ffmpeg's.
- `scripts/compat.py --no-x264` and a CI job check the corpus with a build without libx264.

Drop-in compatibility, second round (`scripts/compat.py`):

- Damaged input is reported at `-v error` (so `ffmpeg -v error -i file -f null -` finds
  broken files): undecodable packets with ffmpeg's `Error submitting packet to decoder`
  line, cut Matroska files, broken Ogg pages, JPEG scans and GIF images.
- SVT-AV1: several encoders in one process (`-chunks`, several outputs) no longer crash or hang now and
  then; starting and stopping them is serialised, and a stopped encoder finishes its pictures first.
- The default bit rates of MP3 and AAC follow the sample rate and channel count as in
  ffmpeg (MP3 mono at 44.1 kHz: 64 kb/s, was 128; AAC mono: 69 kb/s, was 96).
- Corpus: 2,379 of the 2,397 commands of round one and 553 of 570 new ones do what ffmpeg 8.1.2 does.
- Scaler: scaling with every `flags=` value, pixel format conversion and the range handling of `scale` compute
  what swscale computes, for 8-bit formats, for more bits (`yuv4xxp10/12/16`, `p010`) and for `rgb48` /
  `rgba64`. The README says which configuration of ffmpeg that is.
  Against 0.3.0 in CPU time (1080p jobs on four-core CI machines): 1080p to 854x480 takes 1/2 to 1/5, 10-bit scaling 1/2 to 2/3,
  10-bit to 8-bit 1/5 to 1/13; neighbour and most bilinear, area and x86-64 upscaling jobs about the same;
  bicubic and Lanczos downscaling 1.15 to 1.4 times as much, on AArch64 servers up to 1.5 times for upscaling, too,
  and scaled RGB output 1.4 to 1.6 times. ffmpeg needs more than FFFmpeg in all 8-bit scaling jobs measured.
- Frame timing: the clock of filters and encoders is the base frame rate of an MP4 (30 where some frames
  come late, not the average 29.94), so time stamps of files with small jumps are those ffmpeg writes;
  `ffprobe` shows it as `r_frame_rate`. Matroska output notes the duration of pictures that last longer.
- Timing: seeks and stream copies land where ffmpeg's do in MP4, Matroska, MPEG-TS and FLV; edit lists
  are applied when decoding; gaps in audio reach the output; `aresample=async`, `min_comp`,
  `min_hard_comp`, `comp_duration`, `max_soft_comp`, `first_pts`; `-frames` ends the other streams;
  `.m4v`, `.m4a`, `.3gp` and `.f4v` get a constant frame rate; `-muxdelay`, `-muxpreload`, `-copytb`.
- Options that only gave a warning now work: `-report` / `FFREPORT`, `-vstats` / `-vstats_file`,
  `-max_error_rate`, `-abort_on`, `-qphist`, `-fix_sub_duration`; also `-attach`, `-dump_attachment`,
  `-use_editlist`.
- Streams: covers of MP3 / FLAC survive conversion; MP4 and MOV get subtitles only when asked, `.mka`
  no video; unlabeled outputs of `-filter_complex` join the first file whatever is mapped there, and
  several `-filter_complex` graphs can feed each other; `-map 0 -c copy` of an MP4 with chapters works.
- Containers: chapters in MP3 and Ogg; `-flvflags add_keyframe_index`; DASH `-hls_playlist` and
  `-streaming`; `-movflags global_sidx`; HLS master playlists as ffmpeg writes them; 48 kHz MP3 in FLV.
- Errors: the text and exit status of streams a container refuses, wrong stream specifiers, wrong graphs,
  unknown filter options and protocols.
- FFV1 is faster: the range coder of the encoder runs eight slices side by side in vector lanes
  (NEON, AVX2), flat areas are coded and decoded in blocks, and slices are shared out better among threads.

## 0.3.0 — 2026-12-27

- Live streaming: `rtmp://` and `rtmps://` as output (publish), as input (play) and with `-listen 1`
  for one peer, so `-f flv rtmp://a.rtmp.youtube.com/live2/KEY` has something to connect with. H.264,
  AAC, MP3, and HEVC / AV1 / VP9 / Opus / FLAC / AC-3 in Enhanced RTMP. Certificates are verified
  (`-tls_verify 0` and `-ca_file` change that). Tested against ffmpeg, MediaMTX, nginx-rtmp and SRS;
  not with a real stream key at a public service.
- `-re` / `-readrate` start with a burst of 0.5 s and catch up after a stall, as in ffmpeg:
  `-readrate_initial_burst` and `-readrate_catchup` are implemented.
- `q` on standard input stops a live job (network, `-re`, endless `-stream_loop`) like Ctrl-C;
  SIGTERM ends any job that way, with the output files finished.
- HTTP(S) output: `-f hls -method PUT http://…` uploads segments and playlists, other formats go out
  as one chunked request. `-tls_verify` and `-ca_file` also apply to `https://` input.
- `udp://` input and output, unicast and multicast.
- FLV: a live stream joined in the middle starts at its own time, reading its header no longer waits
  for tracks that never come, and timestamps wrap at 32 bits instead of stopping there.

- The name of a software encoder library (`-c:v libx264`) is served by a software encoder when
  the library is not linked — `libfffh264` for H.264 — and no longer by a hardware codec that
  ignores `-crf`.

- New native H.264 encoder, `libfffh264`: written in Rust from the standard, with I / P / B pictures,
  CABAC and CAVLC, the 8x8 transform, CRF / QP / bitrate / VBV rate control and libx264's usual options.
  It replaces OpenH264 as the default software H.264 encoder in builds without libx264 (the prebuilt
  binaries): 23 % fewer bits at equal PSNR and 35 % fewer at equal SSIM (mean of seven clips) in about
  twice the processor time; `-preset ultrafast` takes about as long as OpenH264 with all threads.
  `-c:v libopenh264` still selects the old one. 8-bit 4:2:0 progressive only, no two-pass.

New encoders, written from the published specifications in pure Rust:

- `alac`: 16 / 20 / 24 / 32-bit, mono to 7.1, in MP4 / M4A / MOV / Matroska / CAF (the CAF muxer and
  demuxer handle compressed packets now). Smaller files than ffmpeg's encoder at the default setting on the
  music, speech and 5.1 material tried (1.6-11.7 %), on several cores. ALAC streams report their real layout and
  depth.
- `ac3`: 32 / 44.1 / 48 kHz, mono to 5.1 with LFE, 32-640 kbit/s, with ffmpeg's defaults and metadata
  options; block switching, rematrixing and (on request) coupling. On music, speech and 5.1 at 64-448
  kbit/s its SNR is 0.8 dB above ffmpeg's encoder on average. AC-3 and MP2 can be stored in WAV, and the
  AC-3 decoder drops the encoder delay that MP4 and Matroska signal.
- `mp2`: 16 to 48 kHz, mono and stereo, all bit rates of the format. On music and speech at 48-384 kbit/s
  its SNR is 4 dB above ffmpeg's encoder on average and the noise-to-mask ratio 8 dB lower.
- `ffv1` (encoder and decoder): versions 0, 1 and 3 with slices and checksums, both entropy coders, both
  context models, 8 to 16 bit in 25 pixel formats, in Matroska, AVI, MOV, MP4 and NUT. Files are as large
  as ffmpeg's to within a few bytes, and damaged slices are filled from the picture before.
- New pixel format `bgr0`.

## 0.2.0 — 2026-12-26

- H.264 decoder: CABAC residual parsing with BMI2 and the engine kept in registers on x86-64
  (one thread 1.02–1.17× → 1.07–1.27× against ffmpeg 8.0.1 across seven runner CPU models);
  boundary strengths of a macroblock computed together; fewer thread wake-ups between pipeline
  stages; about 25 % less peak memory with many threads.
- `-c:v libx264` / `libx265` in a build without those libraries prints a warning naming the
  encoder that is used, and `-encoders` lists such names as "accepted name, served by …".
Audio speed and trimming:

- Resampler: channels are processed together (x86-64 and AArch64), frames joined by the pipeline are
  resampled and mixed in one call, explicit 16-bit kernels on x86-64; output unchanged (the
  1019-case matrix stays bit-identical to ffmpeg).
- PCM (de)interleaving and double → integer conversion are faster; packets are read without clearing.
- Audio filters: `firequalizer` / `superequalizer` about 2× faster (their output changes at
  float-rounding level); `silenceremove`, `volumedetect`, `afftdn`, `atempo` and `flanger` faster
  with identical output.
- ALAC, Vorbis and HE-AAC decoding run on several cores (Vorbis with more than two channels on half
  of them).
- Input `-ss` / `-t` / `-to` count in samples as ffmpeg does; `-sseof` must be negative; `-to` not
  behind `-ss` is an error; times are cut at the microsecond; PCM seeks land on the nearest sample.
- The resample / mix matrix, loudnorm reports and trimming are now also compared with ffmpeg on
  Windows x86-64 and Intel macOS.

Drop-in compatibility with the ffmpeg / ffprobe command line (measured, see `scripts/compat.py`):

- New: a corpus of 2,396 command lines as scripts and wrappers really run them (shell recipes, and
  what yt-dlp, pydub, moviepy, imageio, whisper, fluent-ffmpeg and ffmpeg-python issue) in
  `tests/compat/`. `scripts/compat.py` runs each one with the system ffmpeg and with fffmpeg behind
  `ffmpeg` / `ffprobe` names on `PATH` and compares exit status, files (stream layout, packets,
  decoded samples or PSNR) and the stdout / stderr text scripts parse. On macOS
  arm64 against ffmpeg 8.1, 2,305 of them (96.2%) behave the same; the version before this work
  passed 843 (35.2%). The 91 that differ are listed in `tests/compat/known_failures.txt`.
- Command line: ffmpeg's exit statuses and failure lines (missing input 254, invalid data 183,
  unknown encoder / filter 8, bad option 234, ...), `-loglevel` flags, the `-progress` block, the
  final status line, `-benchmark`, the answers to an existing output (`-y` / `-n`), options after
  the last output, `-shortest`, `-r` frame dropping / repeating, `-ss` / `-t` with stream copy,
  `-display_rotation`, `-fflags`, `-map_metadata` from a stream, `-pass` / `-passlogfile` with
  libx264 (the second pass is the stream ffmpeg makes). Started as `ffmpeg` / `ffprobe` the version
  line reads `ffmpeg version 8.1-fffmpeg-<version>`, which wrappers parse.
- fffprobe is rewritten on ffprobe's section model: the writers (`default`, `json`, `csv`,
  `flat`, `ini`, `xml`, `compact`) with their options, `-show_entries` / `-select_streams` /
  `-read_intervals`, packets and frames with side data, `-count_frames` / `-count_packets`, error
  texts and statuses, pipes, HLS and lavfi inputs.
- Containers: the MP4 / MOV muxer is rewritten after ffmpeg's (flavours by name and extension, edit
  lists, fragments with every `-movflags` name, chapter tracks, timecode, tags); Matroska cluster
  layout, tick rounding, attachments, stream start times; gapless audio (MP3 LAME tag, Matroska
  DiscardPadding, Ogg); ID3v2, Xing and Vorbis comments as ffmpeg writes them; NUT, LRC, ffmetadata,
  `streamhash` and every hash name; `concat:` protocol; the concat demuxer's `-safe` rule.
- Segmenting muxers: `segment`, `hls`, `dash` and `tee` with ffmpeg's cut rules, options and
  list / playlist / manifest text.
- Pixel conversion: RGB <-> YUV and RGB -> gray reproduce swscale's unscaled paths bit for bit;
  `scale` converts to the format its chain needs in one pass; the JPEG decoder uses ffmpeg's integer
  inverse transform; PNG `pHYs` and the GIF aspect byte as ffmpeg writes them.
- Filters: video sources (`testsrc`, `testsrc2`, `smptebars`, ...) draw ffmpeg's pictures bit for
  bit; new `xfade`, `zoompan`, `scale2ref`, `delogo`, `framerate`, `minterpolate`, `geq`, `lut3d`,
  `haldclut`, `mpdecimate`, `interlace`, `tblend`, `bbox`, `vfrdet`, `subtitles` / `ass`, the
  `masked*` family and per-pixel `blend` expressions; analysis filters (`showinfo`, `signalstats`,
  `idet`, `freezedetect`, `blackframe`, `scdet`, `silencedetect`, `volumedetect`, `ebur128`,
  `astats`) print ffmpeg's log lines and set its frame metadata; audio effects compute in the
  stream's sample format and in double precision where ffmpeg does; `enable=` timelines;
  `metadata` / `ametadata`, `movie` / `amovie`.
- Changed defaults, to match ffmpeg: Matroska audio defaults to Vorbis; the concat demuxer refuses
  unsafe file names without `-safe 0`; Ogg tags are stream tags; W64 counts the padding of its data
  chunk; a raw picture enters a filter graph without a sample aspect ratio.
- README: "Known differences from the ffmpeg command line" lists what is accepted with a warning,
  what is a no-op, and what is missing.

- macOS: the AV1 / VP9 hardware-decoder query is made when such a stream is opened instead of at
  every start; `fffmpeg -version` takes about 8 ms instead of about 20 ms on an M5.

Packaging and installation (no change to the programs' behaviour):

- Static Linux builds: `fffmpeg-<version>-{x86_64,aarch64}-unknown-linux-musl.tar.gz`, linked
  statically, run on any Linux (Alpine, glibc older than 2.28, `FROM scratch` containers). They use
  the mimalloc allocator: with musl's own allocator the same build took 1.4 to 2.4 times as long as
  the glibc build on our transcoding checks (AArch64); with mimalloc it is within 3% of the glibc
  build on AArch64 and 0 to 19% slower on x86-64 (six jobs on the CI machines; the release workflow
  prints the comparison for every release). The glibc builds remain the default where they run.
- `install.sh` picks the static build on musl systems and where glibc is older than 2.28 (it used
  to stop there), and falls back to it when the glibc build does not start. `FFFMPEG_LIBC=gnu|musl`
  overrides the choice.
- `.deb` and `.rpm` packages for x86-64 and AArch64 as release assets (the glibc binaries in
  `/usr/bin`, licences and documentation in `/usr/share/doc/fffmpeg`).
- Container image `ghcr.io/dogukanerguner/fffmpeg` (amd64 and arm64): the two static binaries in an
  otherwise empty image.
- Homebrew tap: `brew install dogukanerguner/fffmpeg/fffmpeg` installs the prebuilt binaries;
  `fffmpeg-source` builds from source with SVT-AV1. The release's `fffmpeg.rb` asset is now the
  binary formula; the source formula is `fffmpeg-source.rb`.
- Scoop: the repository is a bucket (`scoop bucket add fffmpeg https://github.com/dogukanerguner/fffmpeg`).
  The manifest covers Windows on ARM with the x86-64 build (runs under emulation).
- winget manifest in `packaging/winget` (validated and installed from the local files in CI; not
  submitted to the community repository).
- `cargo binstall --git https://github.com/dogukanerguner/fffmpeg fffmpeg` downloads the release
  archive instead of compiling.
- New workflow `verify-release.yml`: after a release is published it runs the one-line installers
  from the README against the real release on Linux x86-64 / AArch64, macOS arm64 / Intel and
  Windows x64 / ARM64, checks `SHA256SUMS` independently, runs the smoke test on what was installed,
  runs the installer in 18 distribution images, and installs through Homebrew, Scoop, winget,
  cargo-binstall, the `.deb` / `.rpm` packages and the container image.

## 0.1.1 — 2026-12-25

- Channel mixing (`-ac`, `aformat=channel_layouts`, `aresample=ac=…`, `pan`) now reproduces
  libswresample's rematrix stage, and `-ac` + `-ar` + the conversion to the encoder's format are one
  converter. A 1019-case matrix is bit-identical to ffmpeg 9.1 (1017 to ffmpeg 8.x) on Linux x86-64,
  Linux AArch64 and macOS arm64, checked in CI. `aresample` gained `ac`, `clev`, `slev`,
  `lfe_mix_level`. Downmix to float output is no longer normalised (as in ffmpeg). A copy-only
  channel matrix keeps 32-bit integers exact (ffmpeg 9.1 behaviour; differs from 8.x).
- Resampler, mixer and float → integer conversion: explicit SSE2 / AVX / FMA kernels on x86-64 and
  NEON kernels for double precision and any tap count on AArch64; output unchanged.
- Fixed: the output `-ss` / `-t` window is counted in samples; `-t` with `-ar` could come out one
  sample short depending on frame boundaries.
- H.264 decoder: damaged streams now decode identically on every run and thread count (macroblocks
  no slice covered are filled, late slices of a finished picture are rejected, out-of-range
  prediction weights are rejected, size changes from an in-band SPS are followed as ffmpeg does).
- Linux (glibc): the command sets malloc trim / mmap thresholds at start, which removes most of the
  page-fault cost of multi-megabyte frames crossing threads (131k–180k → 19k–24k faults per run on
  the benchmark clip). Skipped when `MALLOC_TRIM_THRESHOLD_` or `MALLOC_MMAP_THRESHOLD_` is set.

## 0.1.0 — 2026-12-25

First public version.

### Engine
- `fffmpeg` and `fffprobe` binaries with an ffmpeg / ffprobe compatible command line.
- Threaded pipeline: demux, decode, filter graph, encode and mux each run on their own thread.
- Filter graphs in ffmpeg syntax (simple chains and labelled complex graphs) with automatic
  pixel format and sample format conversion between filters.
- Stream copy, accurate and keyframe seeking, `-map`, metadata / chapter / disposition handling.
- `lavfi` virtual inputs and `concat` lists.
- Extensions: `-plan` (dry run), `-chunks` (chunk-parallel encoding), order-preserving
  parallel decoding for codecs with independent packets.

### Performance
- Native H.264 decoder (Baseline / Main / High, progressive and interlaced — field pictures and MBAFF —, 8-bit 4:2:0) with NEON kernels and frame
  threading; bit-exact with ffmpeg and now the default software decoder. `-hwaccel none|videotoolbox`
  selects between software and hardware decoding.
- NEON kernels for the JPEG DCT and quantiser, PNG filters, the polyphase scaler and the
  pixel format converter, with scalar fallbacks that give identical output.
- x86-64 counterparts of those kernels and of the resampler's filter loop (SSE2 baseline, SSSE3 /
  SSE4.1 / AVX2 picked at run time, `FFFMPEG_SIMD` caps the tier), bit-identical to the scalar code;
  CRC-32 by carry-less multiplication; a `Bench` workflow that runs `scripts/bench.py` on x86-64
  and AArch64 Linux runners, and a benchmark script that skips codecs a platform does not have.
- Chunk-parallel MP3 and AAC decoding, GOP-parallel software H.264 decoding.
- AV1 encoding through SVT-AV1 when the library is installed (rav1e otherwise).
- Audio frames are merged into larger blocks between decoder and filters; raw video packets
  move through the pipeline without being copied; the muxer wakes as soon as work arrives.
- GIF encoding runs in parallel and takes a `-colors` option.

### Network
- `http://` and `https://` input everywhere a file is accepted (`-i`, `fffprobe`, concat lists, HLS
  playlists): own HTTP/1.1 client with keep-alive, redirects, chunked bodies, range-request seeking
  (falls back to forward-only streaming when the server has no range support), resume after a dropped
  connection, basic auth from the URL, TLS by rustls. New crate `fffmpeg-net`, cargo feature `network`
  (on by default).
- ffmpeg's protocol options: `-rw_timeout`, `-timeout`, `-user_agent`, `-headers`, `-referer`, `-cookies`,
  `-reconnect`, `-reconnect_streamed`, `-reconnect_delay_max`, `-reconnect_max_retries`, `-seekable`,
  `-http_persistent`, `-http_proxy`; `-protocols` lists what the build supports.
- HLS demuxer rewritten: master playlists (highest `BANDWIDTH`, or `-hls_variant N`), alternate audio
  renditions, MPEG-TS, fragmented MP4 (`EXT-X-MAP`) and packed audio segments, `EXT-X-BYTERANGE`,
  `EXT-X-KEY` AES-128, `EXT-X-DISCONTINUITY` with continuous output timestamps, VOD seeking by segment,
  and live playlists (`-live_start_index`, `-max_reload`, `-seg_max_retry`; missing segments are skipped
  with a warning).
- `-fflags +discardcorrupt` drops packets damaged by MPEG-TS transport errors (continuity counter jumps,
  transport error indicator, truncated PES).
- Fixed: fragmented MP4 read from a non-seekable stream stopped after the first fragment when the
  source delivered data in small pieces.
- Not included: rtmp / rtsp / srt / udp, MPEG-DASH, SAMPLE-AES, network output.

- `tcp://` and `unix:` for input and output (connect, or accept one connection with `?listen` /
  `-listen 1`), with ffmpeg's options `timeout`, `rw_timeout`, `listen_timeout`, `recv_buffer_size`,
  `send_buffer_size`, `tcp_nodelay`, `local_addr`, `local_port`; IPv6 literals; formats are probed
  incrementally on sockets; raw video frames are read straight from the socket into the frame
  buffer. `-progress` accepts these URLs too.

### Containers
- MP4 / MOV (progressive, faststart, fragmented), Matroska / WebM, MPEG-TS, HLS, AVI, FLV, IVF,
  Ogg, WAV / RF64 / W64, AIFF, AU, CAF, FLAC, MP3, ADTS, AC-3 / E-AC-3, raw H.264 / HEVC / AV1,
  image sequences, GIF, APNG, YUV4MPEG, raw video, SRT / WebVTT / ASS.

### Codecs
- Native HE-AAC and HE-AAC v2 decoding (`fffmpeg-aac`): SBR per element up to 5.1, parametric stereo, implicit and explicit signalling, ADTS and LATM; `fffprobe` reports the `HE-AAC` / `HE-AACv2` profiles.
- Native AC-3 and E-AC-3 decoders (`fffmpeg-ac3`): all channel modes, 7.1 dependent substreams, AHT, SPX.
- `-ac N` mixes like ffmpeg: the channel layout of the input (WAV channel masks, AC-3 / E-AC-3
  layouts such as `5.1(side)`) and the downmix levels of AC-3 / E-AC-3 streams are used, and the
  matrix is normalised only when the audio passes through an integer sample format.
- `fffprobe` reports the channel layout, bit rate and Atmos profile of AC-3 / E-AC-3 streams from
  their first packet; raw streams with an AC-3 core and dependent E-AC-3 frames are read as E-AC-3.
- Native: FLAC, AAC-LC, PCM family, G.711, ADPCM (IMA WAV, MS), JPEG / MJPEG, PNG, APNG, GIF,
  BMP, PNM, QOI, TGA, TIFF.
- Bridged: MP3, Vorbis, Opus, ALAC, AV1, WebP (Rust libraries); H.264 via OpenH264 (C++);
  H.264 / HEVC / ProRes / AAC via Apple VideoToolbox and AudioToolbox on macOS.

- Optional libx264 bridge (`-c:v libx264`, default H.264 software encoder when the library is
  installed): coded stream byte-identical to ffmpeg's for the same frames and options. GPL; off
  with `FFFMPEG_NO_X264=1`.

### Filters
- The default resampler now reproduces libswresample's (bit-identical to ffmpeg 8.1.2 on macOS arm64
  for a 200-case matrix; x86-64 unverified). Sample counts now equal ffmpeg's (one fewer than before
  for e.g. 48k → 16k). `-ac` with `-ar` follows swresample's order; downmix to float output is no
  longer normalised for 8/16-bit input; float → integer at the encoder rounds like swresample; PCM
  demuxers cut packets like ffmpeg's. `resampler=fff` keeps the previous 80-tap resampler;
  `resampler=soxr` is an error.
- `loudnorm` rewritten to follow ffmpeg's algorithm: bit-identical float output and identical report
  text at 192 kHz and in two-pass linear mode; bit-identical with resampling too (macOS arm64). Behaviour
  changes: dynamic mode now outputs 192 kHz unless `-ar` follows; clips shorter than 3 s get one
  gain and report `linear`; silence prints `-inf`; `stats_file` is supported. About 5.9× faster than
  ffmpeg's (was 9.4× with the old, different algorithm).
- About 175 video filters, audio filters and sources.

See the "Known limitations" section of the README for what is not there yet.
