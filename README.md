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

### Codecs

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

### Command line

The usual options work as in ffmpeg: `-i`, `-f`, `-c[:spec]`, `-map`, `-ss`, `-t`, `-to`,
`-vf`, `-af`, `-filter_complex`, `-b`, `-q`, `-r`, `-s`, `-pix_fmt`, `-ar`, `-ac`,
`-frames`, `-vn/-an/-sn`, `-metadata`, `-map_metadata`, `-map_chapters`, `-disposition`,
`-shortest`, `-stream_loop`, `-re`, `-itsoffset`, `-fs`, `-y/-n`, `-loglevel`, `-progress`,
`-stats`, `-benchmark`, and pass-through of codec / muxer private options (`-crf`,
`-preset`, `-movflags`, `-hls_time`, …).

#### Network input

`-i` (and `fffprobe`, concat lists, HLS playlists) accepts `http://` and `https://` URLs. The client is
pure Rust (TLS by rustls with the bundled Mozilla root certificates), keeps connections alive, follows
redirects, seeks with HTTP range requests (an MP4 with its index at the end is read without downloading
it twice) and resumes a dropped connection at the byte where it stopped. ffmpeg's option names apply,
before `-i`:

| option | effect |
|---|---|
| `-rw_timeout <µs>` (`-timeout`) | Socket connect / read / write timeout. A stalled server ends in an I/O error instead of a hang. Default: none for reads, 30 s to connect. |
| `-user_agent`, `-referer`, `-headers "K: V\r\n…"`, `-cookies` | Request headers. The default `User-Agent` is `fffmpeg/<version>`. |
| `-reconnect 1` | Reconnect on any read error, timeouts included, with exponential back-off. `0`: never. Unset: up to 3 attempts after a dropped connection. |
| `-reconnect_streamed 1` | Also reconnect streams the server cannot resume by range (live streams continue from the live point). |
| `-reconnect_delay_max <s>`, `-reconnect_max_retries <n>` | Bounds for the above (default 120 s). |
| `-seekable -1/0/1`, `-http_persistent 0/1`, `-http_proxy URL` | Range seeking auto / off / forced; keep-alive (default on); proxy. |
| `-live_start_index <n>` | HLS live: first segment, counted from the end when negative (default −3). |
| `-max_reload <n>`, `-seg_max_retry <n>` | HLS live: idle playlist reloads before the stream is considered over (default 3); extra attempts per segment (default 0, a failing segment is skipped with a warning). |
| `-hls_variant <n>` | HLS: play variant *n* of a master playlist instead of the highest `BANDWIDTH` (FFFmpeg extension). |
| `-fflags +discardcorrupt` | Drop packets assembled across lost or erroneous MPEG-TS packets (continuity counter jumps, `transport_error_indicator`, truncated PES). |

`-fflags +genpts/+igndts/+nobuffer`, `-err_detect`, `-allowed_extensions`, `-protocol_whitelist` and
`-multiple_requests` are accepted for command line compatibility and have no effect. HLS input plays one
variant (plus the default alternate audio rendition of its group) rather than exposing every variant as a
program; timestamps stay continuous across `EXT-X-DISCONTINUITY`. TLS certificates are verified, unless
`-tls_verify 0` is given; `-ca_file` replaces the bundled roots.

`fffprobe` supports `-show_format`, `-show_streams`, `-show_packets`, `-show_chapters`,
`-show_entries`, `-select_streams`, `-count_packets` and the `default`, `json`, `csv`,
`flat` and `compact` writers.

#### Live streaming (RTMP / RTMPS)

`rtmp://` and `rtmps://` work as outputs (publish), as inputs (play), and with `-listen 1` as the
server's end for one publisher or one player. To stream a file to YouTube or Twitch:

```sh
fffmpeg -re -i input.mp4 -c:v libx264 -preset veryfast -b:v 4500k -maxrate 4500k -bufsize 9000k -g 60 \
        -c:a aac -b:a 128k -ar 44100 -f flv rtmp://a.rtmp.youtube.com/live2/STREAM-KEY
# encrypted
fffmpeg ... -f flv rtmps://a.rtmps.youtube.com:443/live2/STREAM-KEY
# Twitch
fffmpeg ... -f flv rtmp://live.twitch.tv/app/STREAM-KEY
# a file around the clock
fffmpeg -re -stream_loop -1 -i input.mp4 ... -f flv rtmp://...
# connect again when the server or the network fails
fffmpeg ... -f flv -reconnect 1 rtmp://...
# one encode to two services and a file
fffmpeg ... -flags +global_header -map 0:v -map 0:a -f tee \
        "[f=flv:onfail=ignore:reconnect=1]rtmp://...|[f=flv:onfail=ignore:reconnect=1]rtmp://...|copy.mp4"
# receive one stream, for example from OBS
fffmpeg -listen 1 -i rtmp://0.0.0.0:1935/live/key -c copy recording.mp4
```

The protocol is implemented here, in Rust, from the published specifications; TLS is rustls.

* **Codecs:** H.264, AAC and MP3 as ever; HEVC, AV1, VP9, Opus, FLAC, AC-3 and E-AC-3 in Enhanced RTMP's
  form, which the server has to know. Multitrack is not there.
* **Options:** `-rtmp_app`, `-rtmp_playpath`, `-rtmp_tcurl`, `-rtmp_flashver`, `-rtmp_live`,
  `-rtmp_buffer`, `-rtmp_conn`, `-rtmp_pageurl`, `-rtmp_swfurl`, `-rtmp_subscribe`,
  `-rtmp_enhanced_codecs`, `-rw_timeout` (µs), `-timeout` (seconds to wait for a peer; implies
  `-listen 1`, as in ffmpeg), `-tcp_nodelay`; `-tls_verify`, `-ca_file`, `-cert_file`, `-key_file`.
* **Certificates are verified** for `rtmps://`, against the bundled Mozilla roots or `-ca_file`. ffmpeg
  does not verify them by default. `-tls_verify 0` turns it off, for a self-signed server.
* **Pacing:** `-re` stays half a second ahead of the clock (ffmpeg's `-readrate_initial_burst`) and
  catches up at 1.05× after a stall (`-readrate_catchup`). A slow network shows as `speed=` below 1x;
  data waits in the source, not in memory.
* **Stopping:** Ctrl-C, SIGTERM, or `q` on standard input ends the stream in good order. A lost connection is an
  error with a non-zero exit status, unless reconnecting was asked for:
* **Reconnecting** is opt-in. `-reconnect 1` on an `rtmp(s)://` output (our spelling: ffmpeg knows it for HTTP
  inputs only) opens the output again after 0, 1, 2, 4 … s, up to `-reconnect_delay_max` (120), at most
  `-reconnect_max_retries` times in a row (unlimited). The new connection gets fresh headers and starts at the
  next key frame; what was encoded meanwhile is dropped, and timestamps go on. A server that takes no
  data for 10 s counts as lost (`-rw_timeout`). A refusal ends the run with an error: at once when it is clear
  (wrong credentials, no such application), after five in a row when it may pass (the server hangs up, which is
  also the answer to a wrong key, or the name is in use). Once the server has taken the stream for five seconds,
  only a clear refusal counts, three times in a row. Network errors are retried without end.
  ffmpeg's way works as well: `-map 0 -f fifo -fifo_format flv` with `-attempt_recovery`, `-recovery_wait_time`,
  `-max_recovery_attempts`, `-recover_any_error`, `-restart_with_keyframe`, `-drop_pkts_on_overflow`,
  `-queue_size`, `-recovery_wait_streamtime` and `-format_opts`, with ffmpeg's defaults (without
  `-drop_pkts_on_overflow` the source waits, and only what was under way is lost). `-timeshift` is not
  supported.
* **Hours:** `scripts/soak.py` publishes 4 Mbit/s for two hours by RTMP, SRT, RTSP, HLS and WHIP on a runner of GitHub, once
  copied and once encoded with libx264, and starts the server again every 20 minutes (not for HLS). In December 2026 all of them
  came back every time, sound and picture were never more than 33 ms apart, and the memory hardly grew once the heap had found its
  size: 14 to 18 MB in all with `-c copy` (ffmpeg: 55 to 59 MB). With 15 restarts
  in 130 to 140 minutes, ten of them in the first 20, it was from minute 25 on 0.02 MB more in an hour by SRT (copied and encoded) and by WHIP
  encoded, 0.03 to 0.3 MB by WHIP copied. (libx264 fills 1.1 MB for each of its threads when that one first meets a flash; in ffmpeg, too.
  That can come late: with 6 threads the last of these steps came after 153 minutes, and nothing in the two hours after it.)
  In the encoded streams the clocks that begin anew (MPEG-TS after 26.5 hours, RTP,
  FLV after 49.7 days) were set so that they did on the way.
* **Several outputs:** `-f tee`. Without `use_fifo=1` (or `reconnect=1`) in its brackets a slow server holds up
  the others, as in ffmpeg; `fifo_options=…` takes the options above.
* **User name and password:** `rtmp://user:password@host/app/key` answers the `adobe` and `llnw` challenges as
  ffmpeg does, with both parts as they are written (no percent-decoding, as in ffmpeg). The answers were compared
  with ffmpeg's against a scripted server; none of the servers below knows these schemes. MediaMTX takes
  `rtmp://host/app/key?user=…&pass=…`, which works.
* **Errors** show the server's status code and text. YouTube, Twitch and Facebook answer an unknown
  stream key by hanging up, which is reported as such. Everything we
  print (messages, `-report` files, `fffprobe`'s file name) shows `***` for the stream key, for what follows
  a `?`, and for user names and passwords in any URL. **ffmpeg prints them all**, in its `Output #0` line for
  one. The command line itself stays visible to other users of the machine (`ps`).

What this was tested against: ffmpeg 8.1 in all four roles, packet by packet; and in CI
(`scripts/rtmp-servers.sh`) MediaMTX (rtmp and rtmps), nginx-rtmp and SRS, publishing and pulling.
At YouTube, Twitch and Facebook only the connection was tried, up to the refusal of a made-up key.
**A stream with a real key to any of these services has not been run by us.**

Not supported: RTMPT, RTMPE, the digest handshake and SWF verification of Adobe's Flash servers.

#### Uploads (HTTP) and UDP

* `-f hls -method PUT https://host/live/index.m3u8` sends every segment and playlist in a request of its
  own (`PUT` unless `-method` says otherwise); `delete_segments` sends `DELETE`. `-headers`,
  `-user_agent`, `-tls_verify` and `-ca_file` apply. A refused request ends the job, or with
  `-ignore_io_errors 1` prints a warning. `single_file`, `append_list` and `-hls_enc` need local files.
* `-f dash https://host/live/o.mpd` does the same with segments and manifest (`-single_file` needs local files). With
  `-streaming 1` a segment is on its way while it is made, a chunk for each fragment, so that a server that passes on
  what it has gives low latency: see below.
* Any other format that can be written without seeking goes out as one request in chunks:
  `-f mpegts -method PUT http://host/file.ts` (default `POST`, as in ffmpeg).
* `-f mpegts udp://host:port` and `-i udp://@:port`, unicast or multicast, with `pkt_size`, `localaddr`,
  `localport`, `ttl`, `reuse`, `broadcast`, `buffer_size`, `fifo_size` and `timeout` (µs), in the URL
  query or as options. MPEG-TS is sent as seven whole packets per datagram (1316 bytes) unless `pkt_size`
  is given; ffmpeg fills 1472 bytes.

#### HLS and DASH: low latency, and what differs from ffmpeg

* **DASH, low latency:** `-ldash 1 -streaming 1 -use_timeline 0 -utc_timing_url <url>` as in ffmpeg, with `-target_latency`,
  `-min_playback_rate`, `-max_playback_rate` and `-write_prft`. The server has to pass segments on while they come in.
* **HLS, low latency** (ffmpeg's `hls` cannot do this): `-hls_segment_type fmp4 -hls_part_time 0.2` writes each segment
  in parts of 0.2 seconds as well (`#EXT-X-PART`), and the playlist after each. Players get below a second only if the server lets
  them wait for the next part, which web servers cannot do. **`-hls_serve :8080`** gives the files out itself and can:
  `http://127.0.0.1:8080/live.m3u8`, with blocking reload, preload hints and rendition reports. In Chrome on the same machine hls.js
  stayed 0.35 to 0.55 seconds behind and Shaka 0.2, without a stall (by the date in the playlist; hls.js itself counts 0.8 to 1.05). From another web server the same files play 2.7 seconds behind
  (segments of 2 seconds).
  Apple's players want HTTP/2 for low latency and were not tried.
* **There is no TLS and no password in `-hls_serve`.** `:8080` therefore listens on 127.0.0.1, for this machine only. With
  `-hls_serve 0.0.0.0:8080` (or `[::]:8080`) everyone who reaches the port can watch, and with `-hls_enc` gets the key as well; for the
  internet put a proxy with HTTPS in front. Pages of any origin may read the stream (`Access-Control-Allow-Origin: *`), because players
  need that; so may a page that is open in a browser on this machine. It gives out the files that this output has written and no others: a link or another file
  put in their place is not found. It takes 100 connections, 32 from one address (a proxy on the same machine may use all),
  16 KB of request within 10 seconds, `GET`, `HEAD` and `OPTIONS`; what waits for the next part is answered after 30 seconds at the latest.
* **Players:** `scripts/hls-servers.sh` plays all of this in hls.js, Shaka and dash.js in Chrome. Apple's `mediastreamvalidator`
  needs an account and was **not** run, nor was Safari.
* **Conformance:** `scripts/dash-conformance.sh`: all manifests are valid by the schema of MPEG-DASH, and the DASH-IF's checker says about our
  files what it says about ffmpeg's, no more and no less. (It is not content with either: among others it asks for
  `avc3`, roles for the sound, and no edit lists. With a `SegmentTimeline` it breaks off at the segments of both, and only
  the manifests were compared.)
* The playlists and manifests are the same as ffmpeg's in the cases we compared, except:
  * **WebVTT beside MPEG-TS segments** has the `X-TIMESTAMP-MAP` that says where zero is. Without it (ffmpeg) hls.js and Shaka showed
    the subtitles up to 1.4 seconds too early. A cue that lasts over the end of a segment is in both, as the specification asks.
    With `single_file` the subtitles are still one file for each segment (ffmpeg's playlist gives them the byte ranges of the video).
  * `-hls_segment_size`: byte ranges and the number of the first segment fit the files; ffmpeg's ranges run over their ends.
  * `-hls_key_info_file`: `BANDWIDTH` counts the padding of the encrypted segments.
  * `-f dash -hls_playlist 1`: the master playlist has what the HLS specification asks for, brought up to date with every segment: `BANDWIDTH` is the
    peak (the largest rate of segments in a row that last 0.5 to 1.5 target durations together) and `AVERAGE-BANDWIDTH` the average of all segments, each with
    the sound added. ffmpeg writes `BANDWIDTH` once, from the first segment, and no average: 4896055 for a clip with
    5527612 at its peak and 5235833 on average.
  * The length of the last segment is that of its packets; ffmpeg counts the first packet of the whole stream instead of the segment's
    own first one, which shows when they differ (AAC that ends with a short packet: 0.0232 seconds instead of 0.0185).
  * `-frag_type duration` with B pictures: the times in the `sidx` boxes are the earliest shown in each fragment.
* Without `-ldash` the manifest asks players to stay one segment behind (`suggestedPresentationDelay`), as ffmpeg's does. That is
  tight: dash.js stopped now and then with either tool; Shaka did not.
* Not supported: `-lhls`, `-index_correction`, `-frag_type pframes`, WebM segments in DASH. Our own HLS *input* does not
  read subtitle playlists.

#### SRT

`srt://host:port` for input and output, in pure Rust, written from the protocol's Internet-Draft:

```sh
fffmpeg -re -i in.mp4 -c copy -f mpegts 'srt://host:9000?streamid=publish:live/x&passphrase=...&latency=200000'
fffmpeg -i 'srt://:9000?mode=listener' -c copy out.ts
```

* Caller, listener or `mode=rendezvous` (both ends call each other, from the port that they call; `localaddr` and
  `localport` say otherwise), each of them sending or receiving; `connect_timeout` (ms, ten times as long for a
  rendezvous, as in ffmpeg; the rendezvous of ffmpeg 6.1 did not even work between two ffmpegs in our checks, that
  of libsrt's own tool works with ours), `listen_timeout`, `timeout` / `rw_timeout` (µs), `ipv6only`.
* `max_callers=N` with a listener that sends (not in ffmpeg): up to N receivers at once, who come and go while the
  output runs. It starts with the first one. A receiver whose connection is too slow for the stream misses parts of
  it, the others do not wait.
* Live mode: lost packets are sent again, everything is handed out `latency` µs after it was sent (default
  120 ms, the larger value of the two sides counts; also `rcvlatency`, `peerlatency`), and what comes later than
  that is dropped (`tlpktdrop`, `snddropdelay`). How much was lost is said at the end.
* Encryption with a `passphrase`: AES-128, 192 or 256 in counter mode (`pbkeylen`), changing keys
  (`kmrefreshrate`, `kmpreannounce`); `cryptomode=gcm` for AES-GCM, which notices changed packets (checked
  against libsrt 1.5.4 only, where it is a preview and off by default; ffmpeg has no such option). A peer without the
  right passphrase is refused unless `enforced_encryption` is 0. Passphrases and stream ids are not printed.
* `streamid`, `payload_size` / `pkt_size` (default 1316), `maxbw`, `inputbw`, `oheadbw`, `mss`, `ffs`, `nakreport`,
  `linger`, `sndbuf`, `rcvbuf`, `lossmaxttl`, `minversion`, `iptos`, `ipttl`, `recv_buffer_size`, `send_buffer_size`.
  Units are ffmpeg's. Options go in the URL's query (percent-encoded) or in front of the URL.
* `-reconnect 1`, `-f fifo` and `tee` work as for RTMP (see there). A sender that listens waits for the next receiver.
* At the end the sender waits until everything has arrived and was handed out (`linger`: at most so many seconds).
  ffmpeg does not: the last packets that it sends are often lost.
* How long a gap may just be packets out of order is learned from the stream; with `lossmaxttl=N` it is counted in
  packets, at most N.
* Without `-re` a file goes out as fast as SRT allows (1 Gbit/s unless `maxbw` says less), and what the network then
  loses can only be repaired within the latency: use `-re`, or a latency of seconds.

Checked in CI (`scripts/srt-servers.sh`) against ffmpeg with libsrt in all roles and both directions, with 2, 10 and
30 % of the packets lost, and against MediaMTX and SRS.

**Missing**: connection groups (bonding), the packet filter (forward error correction), the file and buffer modes
(`transtype=file`, `messageapi=0`), several callers for an input, and peers older than SRT 1.3. The first three are
refused with an error.

#### RTSP and RTP

`rtsp://` and `rtsps://`, the way cameras and media servers offer and take their streams, and RTP without a server,
in pure Rust, written from the RFCs:

```sh
fffmpeg -rtsp_transport tcp -i rtsp://user:password@camera/stream -c copy out.mp4
fffmpeg -re -i in.mp4 -c copy -f rtsp rtsp://server:8554/live           # publish (ANNOUNCE, RECORD)
fffmpeg -listen_timeout 60 -i rtsp://0.0.0.0:8554/live -c copy out.mp4  # wait for a publisher
fffmpeg -re -i in.mp4 -c copy -rtsp_flags listen -f rtsp rtsp://user:password@0.0.0.0:8554/live  # serve players
fffmpeg -re -i in.mp4 -map 0:v -c copy -f rtp rtp://host:5004 -map 0:a -c copy -f rtp rtp://host:5006 -sdp_file s.sdp
fffmpeg -i s.sdp -c copy out.mp4
fffmpeg -re -i in.mp4 -map 0:v -c copy -srtp_out_suite AES_CM_128_HMAC_SHA1_80 -srtp_out_params KEY -f rtp srtp://host:5004 -sdp_file s.sdp
```

* H.264, H.265, AAC (also as MP4A-LATM; `-rtpflags latm` sends it so), Opus and G.711 (A-law, µ-law), both ways. Incoming streams of other kinds, such as a camera's
  metadata, are left out with a warning; `-allowed_media_types video` leaves out the sound.
* `-rtsp_transport udp`, `tcp` (through the control connection) or `udp+tcp`. Without it: UDP, and TCP if the server
  refuses UDP or, for inputs, nothing arrives within 5 seconds; `-rtsp_flags prefer_tcp` turns that around. For inputs
  also `udp_multicast`, and `http` / `https`: everything through an HTTP tunnel. `rtsps://` always uses TCP.
* Datagrams are put in order; a missing one is waited for `max_delay` µs (default 100000) or until
  `reorder_queue_size` (500) wait behind it. A picture without all of its parts is left out. How much was lost is
  said with `-v verbose`.
* Sound and picture are brought in step with the sender's clock (RTCP reports, `RTP-Info`), and what is sent has such
  reports, also when each stream is an output of its own.
* Basic and Digest (MD5, SHA-256) authentication; passwords are not printed, and not sent on to another server after a
  redirection. `rtsps://` checks the certificate (`-ca_file`, `-tls_verify 0`). A listener whose URL has
  a user and a password asks for them (Digest, MD5) and goes on waiting when they are wrong.
* `-rtsp_flags listen` on an output (ffmpeg has no such thing) makes it a server for players: it waits for the first one
  (`-listen_timeout` in seconds), then goes on whether somebody is there or not. Others can join and leave at any time and
  begin with a key picture, which libx264 and libfffh264 make when somebody comes. Over UDP or TCP, `rtsps://` with `-cert_file` and
  `-key_file`; up to 200 connections. `-rtsp_transport udp_multicast` (or `udp_multicast+tcp`)
  sends once for all players that receive by multicast: to an address of 239.255.0.0/16 or to `-multicast_address`, with `-ttl` (16), through the network
  that the server listens on or that of `-localaddr`. Everybody in that network can receive it, password or not. A player that is too slow for the stream misses pictures, the others do not.
* `timeout` / `rw_timeout` (µs; default: 15 seconds for connecting and answers, no limit for media; `stimeout`, the old
  name, works too), `buffer_size`, `min_port` / `max_port`, `user_agent`, `pkt_size`; `-reconnect 1` for outputs as with
  RTMP.
* `rtp://` takes one stream per output, as in ffmpeg. The session description of all of them goes to the file of
  `-sdp_file`, or to standard output. `ttl`, `rtcpport`, `localrtpport`, `localaddr`, `pkt_size` in the URL or as
  options; `payload_type`, `ssrc`, `seq`, `rtp_timestamp`, `rtpflags` (`skip_rtcp`, `h264_mode0`, `send_bye`). `-f rtp_mpegts` sends a
  transport stream. An input `rtp://` works for what needs no description: G.711 and MPEG-TS.
* `srtp://` is the same encrypted (RFC 3711), with ffmpeg's options: `-srtp_out_suite` (`AES_CM_128_HMAC_SHA1_80` or `…_32`) and
  `-srtp_out_params` (16 bytes of key and 14 of salt in Base64, e.g. from `openssl rand -base64 30`), for `srtp://` inputs `-srtp_in_…`. The key goes into the
  session description (`a=crypto`), as with ffmpeg: whoever has that can watch. The options with `rtp://` are an error, not a
  stream in the clear.
* `.sdp` inputs end with an error after 10 seconds of silence (`-listen_timeout` in seconds), or when the sender says
  goodbye.

Checked in CI against other implementations, over UDP and TCP: that pictures and audio packets are those of the source,
without gaps, and sound and picture as far apart as there.

* Inputs (`scripts/rtsp-servers.sh`): MediaMTX, GStreamer's RTSP server, live555 and ffmpeg's packets.
* `rtp://` with `.sdp` files (`scripts/rtp-servers.sh`), sending and receiving: ffmpeg and GStreamer. Publishing: to
  MediaMTX (also `rtsps://`, with a password, over a restart with `-reconnect 1`) and to ffmpeg as the listener.
  Listening: to ffmpeg (also with a password) and GStreamer's `rtspclientsink`. HTTP tunnel: GStreamer's server and live555.
  Multicast: GStreamer's server and MediaMTX.
* SRTP, both suites and both ways: ffmpeg (`srtp://` and `.sdp`) and GStreamer (`srtpenc`, `srtpdec`).
* Serving: ffmpeg, GStreamer and MediaMTX as players, over UDP and TCP and by multicast, several at once and one after the other. MP4A-LATM
  with ffmpeg (which needs `-copyinkf` to copy it), GStreamer and MediaMTX. IPv6: ffmpeg and MediaMTX, multicast only `rtp://` between
  two of ours.
* H.264 with B pictures: MediaMTX and GStreamer go by the arrival of the packets, not by the sender's reports, and take
  a key picture for one that is shown when it comes. When publishing, pictures therefore leave together with the sound of their
  time (a delay of a few pictures); after MediaMTX the sound is then within one picture of its place (before: 0.13 s late). `rtp://` holds pictures
  back in the same way, by their own times, for receivers such as GStreamer's `sdpdemux`.
* Not checked against another implementation: redirections, tunnels through HTTPS, `-reconnect 1` over UDP, and
  SHA-256 authentication (only with the example of RFC 7616: MediaMTX asks for MD5).

**Missing**: SRTP with `rtsp://`, serving players through HTTP tunnels, seeking, and other payload formats. These
are refused with an error or left out with a warning.

#### WHIP (WebRTC) output

`-f whip https://server/path/whip` publishes to a WebRTC server (RFC 9725), whose viewers see the stream in a browser
without the seconds of HLS:

```
fffmpeg -re -i in.mp4 -c:v libx264 -preset veryfast -g 60 -c:a libopus -f whip -authorization TOKEN https://server/live/whip
```

H.264 and Opus, one stream of each at most; other codecs are refused. WebRTC has no B pictures: libx264 and libfffh264
get `-bf 0` unless you say otherwise, and a copied stream that has some is refused. A key picture is made when the server
asks for one (with `-c copy` the next one has to do), and packets that the server misses are sent again. Some
servers take no profile but baseline: `-profile:v baseline`.

| option | meaning |
|---|---|
| `authorization` | token for the server (`Authorization: Bearer`); never shown in logs. `user:password@` in the URL works, too |
| `handshake_timeout` | milliseconds for finding the way and the DTLS handshake, default 10000 |
| `rtp_history` | so many packets of each stream can be sent again, 64 to 2048, default 512 |
| `pkt_size` | largest packet, default 1200 bytes |
| `whip_flags dtls_active` | begin the DTLS handshake whatever the server says. Without a flag that is offered, and left to the server if it refuses (RFC 9725) |
| `whip_flags dtls_actpass` | leave it to the server from the start |
| `whip_flags rtx` | send lost packets again in a stream of their own (RTX, RFC 4588) if the server agrees. Not the default: MediaMTX passed on 62 % of the pictures with it, 75 % without (10 % lost, 4 Mbit/s) |
| `cert_file`, `key_file` | a certificate for DTLS (P-256, PKCS#8), default: a new one for every connection |
| `ice_server` | TURN servers, separated by spaces: `turn:user:password@host:3478`, by TCP with `?transport=tcp`, by TLS with `turns:`. Without it those that the WHIP server names are used |
| `ice_transport_policy` | `all` (default) or `relay`: only through a TURN server, and our own address is not told |
| `rtp_timestamp` | RTP time of time 0, default: random |
| `reconnect 1` | come back when the server was away, as for `rtmp://` |

and those of `https://` (`ca_file`, `tls_verify`, `headers`, `timeout`).

The media is encrypted (DTLS 1.2, SRTP with AES-GCM or AES-CM/HMAC-SHA1), and the server's certificate has to be the one
that its answer names. ICE, SRTP, the certificates and the session are implemented here from the RFCs and checked with
their test vectors; the state machine of DTLS is that of the crate `dimpl`. WHIP is part of the feature `network` and
relies on `ring` for its cryptography, as TLS does here: that crate has parts in C and assembly.

Checked in CI on Linux (`scripts/whip-servers.sh`) against MediaMTX 1.23 (also with TLS, passwords, a restart of the server
and lost packets), GStreamer 1.28's `webrtcbin` and aiortc: without loss, the pictures and packets of sound that are compared
arrive as in the source and in step. With 10 % of all UDP packets lost, MediaMTX still passes on the pictures of a 0.8 Mbit/s
stream and about nine of ten packets of sound. At 4 Mbit/s it often gives up on a missing packet before it can be sent again;
once losses are reported, packets are therefore sent again two or three times and key pictures are spread out. Of the pictures
of 10 s, 100 % were right with 2 % lost, 95 % with 5 % and 75 % with 10 % (four runs each, 65 to 79 % in single runs at 10 %).
On Windows (`scripts/whip-windows.sh`) it is only checked that MediaMTX connects in
both roles and that picture and sound come through. Browsers, and hosted services such as Twitch or Cloudflare, have not
been tried.

**When the network has less room** the encoder makes fewer bits. The server's reports about arrivals (transport-wide
congestion control; or its own number, REMB) show that packets wait or get lost, and libx264, libfffh264 and VideoToolbox go
down to what comes through, never above `-b:v`, and up again afterwards. libx264 can only do that with a buffer: with `-b:v`
alone it gets a very large one (`-maxrate` four times, `-bufsize` eight times that rate); with `-crf` give both yourself.
Measured in CI with 4 Mbit/s of libx264 through a way that had room for 1.5 Mbit/s for half a minute (MediaMTX): 402 to 407 of 420
pictures arrive meanwhile, at about 1.0 Mbit/s; without this response it was 310 and 325. In the seconds 10 to 24 after the way is
free again it sends 3.8 to 3.9 Mbit/s.

With `-c copy` nobody can make fewer bits. When packets wait on the way, pictures are left out with a warning: first those that no other
picture needs, then all up to the next key picture. In the same test about a quarter of the pictures arrive (100 to 166 of 420 in
seven runs) with 11 to 61 complaints of the decoder; when all are sent, 252 to 281 arrive with 258 to 303 complaints. Losses alone
leave nothing out.

**Connecting with losses**: with 10 % of all packets lost, 200 of 200 connections to MediaMTX came about, half of them within 0.11 s,
9 of 10 within 0.46 s, and one took more than a second (1.23 s). For that FFFmpeg begins the DTLS handshake itself, unless the server
refuses. With `-whip_flags dtls_actpass`, MediaMTX begins it and sends a lost message again only after a second: then it is one in five.

**Networks without UDP**: a TURN server (RFC 8656) passes everything on. It is asked at the same time as the direct way is
tried, and its address is sent to the WHIP server afterwards (trickle ICE). Checked in CI with coturn and MediaMTX by UDP, TCP
and TLS, and with a firewall rule that drops our UDP to the server. The TURN server has to have an IPv4 address to give.

**Missing**: STUN servers, ICE over TCP without a TURN server, ICE restarts,
H.265, VP8, VP9 and AV1, and simulcast.

#### WHEP (WebRTC) input

`-f whep -i https://server/path/whep` watches a stream of a WebRTC server (ffmpeg has no such input): H.264 or H.265, and Opus or
G.711. Missing packets are asked for again and waited for (`-max_delay`, µs, default 400000), and a key picture is asked for at the
beginning. `authorization`, `handshake_timeout`, `cert_file`, `ice_server` and the options of `https://` as for WHIP. Checked in CI
against MediaMTX with H.264, H.265, Opus, PCMU and PCMA; with 5 % of the packets lost every picture still arrived as in the source.

#### Icecast output

`-f mp3 icecast://source:password@host:8000/live.mp3`, and `ogg`, `adts` and other formats without a length:
`content_type` (default: by the ending of the mountpoint, or `audio/mpeg`), `ice_name`, `ice_description`, `ice_genre`,
`ice_url`, `ice_public`, `password`, `legacy_icecast`, `tls`, `user_agent`. Checked in CI against Icecast 2 with MP3, Opus
and AAC, also with `tls`.

#### Sockets (`tcp://`, `unix:`)

Inputs and outputs can be TCP or Unix domain sockets, connecting or listening, as in ffmpeg:
`-f rawvideo -pix_fmt rgba -s 1920x1080 -r 60 -i 'tcp://127.0.0.1:9000?listen'`,
`-f mpegts tcp://host:9000`, `-listen 1 -i unix:/tmp/frames.sock`. They are non-seekable streams
like a pipe (formats are probed when `-f` is absent). Measured on a loaded M5 over loopback, 1080p
RGBA frames arrived at about 700–1000 frames/s over TCP for both FFFmpeg and ffmpeg (a tie: the
kernel copy is the limit), against about 540 through stdin. Options (`-opt` before the URL or
`?opt=value` in a `tcp://` URL): `listen`, `timeout` (µs; ms for `unix:`), `rw_timeout` (µs),
`listen_timeout` (ms), `recv_buffer_size`, `send_buffer_size`, `tcp_nodelay`, `local_addr`,
`local_port`. On macOS a Unix-socket sender should raise its `SO_SNDBUF` (the default 8 KiB limits
it to about 100 frames/s). Unlike ffmpeg, a connection that is reset or times out mid-stream ends
with exit status 1 after what arrived has been written. Unix sockets are not available on Windows.
Sockets have only been run on macOS so far.

#### H.264 encoding with libx264

When libx264 is installed at build time (`brew install x264`, `apt install libx264-dev`),
`-c:v libx264` — and `-c:v h264` or an MP4 output with no `-c:v`, as in ffmpeg — encodes through
it with ffmpeg's parameter mapping (`-preset`, `-tune`, `-profile:v`, `-level`, `-crf`, `-qp`,
`-b:v` / `-maxrate` / `-bufsize`, `-g`, `-bf`, `-refs`, `-x264-params`, `-x264opts`,
`-force_key_frames`, 8- and 10-bit 4:2:0 / 4:2:2 / 4:4:4). Given the same frames and options the
coded stream is **byte-identical to ffmpeg 8.1.2's** (about 140 compared cases across presets,
CRF values, tunes, profiles, pixel formats, sizes, frame rates and MP4 / MKV / MPEG-TS), so frame
hashes of the output do not change. It is not identical when the thread count differs (an x264
property: pin `-threads N` across machines), with multi-threaded VBV (x264 itself is not
deterministic there), or, against ffmpeg on x86-64, with one of the few conversions that differ there
(see the scaler under known differences). Speed is a tie: it is the same library. Two-pass (`-pass 1` / `2` / `3`, `-passlogfile`) writes and reads
the statistics file under ffmpeg's name (`ffmpeg2pass-0.log`), and the second pass is the same stream. Only
macOS arm64 with x264 build 165 has been run. **libx264 is GPL-2.0-or-later: a binary built with
it and distributed falls under the GPL.** Build with `FFFMPEG_NO_X264=1` (or without the `x264`
feature) to leave it out; the prebuilt release binaries do. H.264 is then encoded by `libfffh264`.

#### H.264 encoding without libx264 (`libfffh264`)

FFFmpeg has its own H.264 encoder, written in Rust from the standard (no C, no code of another
encoder). It is `-c:v libfffh264`, and the default software H.264 encoder of a build without libx264
(`-c:v h264`, `-c:v libx264` with a warning, or an MP4 output with no `-c:v`), on every platform. libx264
comes first where it is built in; hardware encoders and OpenH264 (`-c:v libopenh264`) are used when they
are named. **A software encoder costs far more CPU time than the hardware encoder of a Mac**: for speed
or battery life rather than size, name that one, `-c:v h264_videotoolbox` with `-b:v`, `-q:v` (1–100)
or `-crf` (mapped to its quality scale).

It takes libx264's usual options: `-preset ultrafast … veryslow`, `-crf`, `-qp`, `-b:v`, `-maxrate` /
`-bufsize`, `-pass 1` / `-pass 2` / `-passlogfile`, `-g`, `-bf`, `-refs`, `-profile:v`, `-level`, `-tune`,
`-threads`, `-force_key_frames`, `-nal-hrd`, `-intra-refresh`, `-aud`, and `-x264-params` for the parameters it has (also
`filler`, `vbv-init` and `chroma-me`); others are errors. The
default preset is `medium` and the default CRF 23, as with libx264. The stream does not depend on the
number of threads or the platform.

**CRF is on libx264's scale.** At the same preset and the same CRF (18, 23, 28, 33) the mean PSNR over 15
clips (352x288 to 1920x1080, 24 to 60 frames/s: film, sports, talking heads, animation, screen
captures) is within 0.03 dB of libx264's for each preset from `ultrafast` to `veryslow`. Single clips
differ: the standard deviation is 0.28–0.41 dB from `faster` on, 0.5 dB for `veryfast`, 0.4 dB for `superfast` and
0.83 dB for `ultrafast`; the largest difference with `medium` was 1.2 dB. A 16th clip, a noisy night scene, came out
up to 2 dB lower at CRF 18. (`ultrafast` and `superfast` have changed since: on 14 clips they are now 0.07 and 0.18 dB below libx264's.) The bit rate at the same CRF was 6–16 % lower on average (`ultrafast`
34 %); with `medium` 0.66–1.11× for single clips. With `-tune psnr` and `-tune ssim` the mean
is within 0.02–0.23 dB for `veryfast`, `medium` and `slow`, but with the latter single clips spread by 1.0–1.2 dB; with `-tune zerolatency` the match is looser, too.

**Fades and flashes** are coded with explicit weights in P pictures from `superfast` on (not in Baseline streams):
the look-ahead finds the change of brightness and checks that a weight pays. On five clips with fades, a cross-fade
and flashes this saves 15 to 17 % of the bits at each of `superfast`, `veryfast`, `medium` and `slow`; other clips take
as many as before. `-weightp 0` turns it off; `1` and `2` mean the same here. B pictures have no weights of their own;
where the estimates favour it, a fade gets fewer of them (`faster` and slower).

**Bit rate and buffer.** With `-maxrate` / `-bufsize` every coded picture is checked against the buffer and
coded again if it does not fit; with a small buffer the quantiser also follows the size of the picture row by row. The
statistics file of `-pass 1` is the encoder's own; one written by libx264 is refused.

For live streaming and broadcast, under libx264's names:

* **`-nal-hrd cbr`** (with `-b:v` = `-maxrate` and `-bufsize`): the buffer parameters and the time of every picture are in the
  stream (buffering period and picture timing messages), and filler data keeps the rate constant. `-nal-hrd vbr` only
  signals. `-x264-params filler=1` fills without signalling, `vbv-init` sets how full the buffer starts (0.9).
* **`-intra-refresh 1`**: instead of key pictures a column of intra macroblocks moves across the pictures, once per `-g`.
  No picture is much larger than the others. A decoder can start where one begins (marked in the stream, and the packet is a key
  packet) and has exact pictures when it is through. There are no B pictures then.
* `-tune zerolatency` hands out every picture at once.

Against libx264 at the same settings, on 530 pictures of six 720p clips one after another at 1, 2, 4 and 8 Mbit/s
(PSNR; a replay of the standard's buffer model finds violations):

| | bits at equal PSNR | filler data, ours / x264 | buffer empty (pictures), ours / x264 |
|---|---|---|---|
| `veryfast`, CBR, buffer 1 s | −28 % | 0–6 % / 14–24 % | 0 / 0 |
| `medium`, CBR, buffer 2 s | −31 % | 0–5 % / 11–13 % | 0 / 0 |
| `medium`, average at half the maximum rate, buffer 1 s | −11 % | – | 0 / 0 |
| `veryfast -tune zerolatency`, CBR, buffer 0.5 s | −5 % | 2–11 % / 7–12 % | 0 / 0 |
| the same with `-intra-refresh 1`, buffer 0.1 s | −1 % | 3–12 % / 9–14 % | 0 / 0 |
| `ultrafast`, likewise | −47 % | 2–11 % / 8–12 % | 0 / 0 |
| `superfast`, likewise, buffer for one picture | −23 % | 15–18 % / 15–22 % | 0 / 55 |

The bit rate is met within 1.2 %, 1.8 % in the third row (libx264: 1.1 %, and up to 6 % below the average there). The worst single
picture is 0.4 to 1.6 dB better than libx264's in the first three rows and 0.2 to 0.6 dB lower in the fourth. A buffer for one picture is too small for
some of these pictures at 1 and 2 Mbit/s even with the coarsest quantiser: they are coded without most of their residual, so that none is
late. The worst one was 2.4 dB lower than libx264's at 1 Mbit/s, where that one's buffer ran empty 52 times.

10 bits (High 10, `-pix_fmt yuv420p10le`) work with every preset and option above except `ultrafast`'s Constrained Baseline. As with libx264, a source
with 10 bits is encoded with 10 bits unless `-pix_fmt yuv420p` asks for 8 (WHIP outputs always get 8), `-crf` means the same as
with 8 bits, and `-qp` runs from 0 to 63: 12 more than with 8 bits for the same quantiser.

4:2:2 (High 4:2:2, `-pix_fmt yuv422p` or `yuv422p10le`) and 4:4:4 (High 4:4:4 Predictive, `yuv444p` or `yuv444p10le`) work in the same way, with
every preset. As with libx264 a 4:2:2 source stays 4:2:2, and 4:4:4 and RGB sources (PNG and GIF pictures, many filters) become 4:4:4; most
browsers and hardware decoders play only 4:2:0, which `-pix_fmt yuv420p` gives (WHIP outputs always get it).

`-crf 0` with 8 bits and `-qp 0` are lossless, as with libx264 (High 4:4:4 Predictive, which few players take).

Not there: interlaced coding, RGB without conversion to YUV (`libx264rgb`).

Bits needed for equal quality against **libx264 at the same preset** (BD-rate, CRF 18–33, mean of the 15
clips; negative is better), overall PSNR / SSIM:

| `ultrafast` | `superfast` | `veryfast` | `faster` | `fast` | `medium` | `slow` | `slower` | `veryslow` |
|---|---|---|---|---|---|---|---|---|
| −32 / −32 % ¹ | −14 / −12 % ¹ | −6 / −5 % | −3 / −5 % | −5 / −3 % | −9 / −9 % | −12 / −11 % | −14 / −12 % | −13 / −11 % |

¹ Measured again after both became faster, with 14 clips reduced to 640x360 and 960x540; on these it was −34 and −15 % (PSNR) before.

These are the defaults of both, which in libx264 give up some PSNR and SSIM for the look of the picture. With the same `-tune` on both sides
(`-tune psnr`: PSNR; `-tune ssim`: SSIM):

| | `veryfast` | `medium` | `slow` |
|---|---|---|---|
| `-tune psnr` | −4 % | 0 % | 0 % |
| `-tune ssim` | −4 % | −2 % | −1 % |

From `superfast` on, single clips range from −27 % to +7 % (PSNR), with `medium` from −21 % to +1 %. Against other references (mean of the same 15 clips; OpenH264 with a fixed
quantiser):

| | against OpenH264 | against x264 `veryfast` | against x264 `medium` | `medium -tune psnr` / `-tune ssim` |
|---|---|---|---|---|
| `ultrafast` | **+10 % / +9 %** | +42 % / +70 % | +55 % / +84 % | +73 % PSNR / +99 % SSIM |
| `superfast` | −16 % / −28 % | +8 % / +11 % | +19 % / +20 % | +35 % PSNR / +30 % SSIM |
| `veryfast` | −27 % / −39 % | −6 % / −5 % | +4 % / +3 % | +17 % PSNR / +12 % SSIM |
| `medium` (default) | −36 % / −46 % | −18 % / −16 % | −9 % / −9 % | +2 % PSNR / −1 % SSIM |
| `slow` | −38 % / −48 % | −21 % / −18 % | −13 % / −12 % | −2 % PSNR / −4 % SSIM |

`ultrafast` stays within Constrained Baseline, as libx264's does (no B pictures, no CABAC, no 8x8 transform), for
cheap decoding and low delay. OpenH264 uses CABAC by default, which is the whole difference: against
`-coder cavlc` it needed 4 % fewer bits (PSNR) and 5 % fewer (SSIM) in 0.5.1. Single clips range from −4 % to +32 % against
the default. `superfast` needs fewer bits than OpenH264 on 14 of the 15 clips by PSNR (+2 % on the other) and
on each by SSIM; `veryfast` and slower on each by both.

Encoding time relative to libx264 at the same preset and CRF 25 (both through the command line; geometric mean of four camera
clips and a test pattern, 720p and 1080p, on GitHub's 4 vCPU runners, best of three; ranges are over the runs;
below 1 is faster; `scripts/bench.py --encoder` measures it):

| | x86-64 (EPYC 9V74), one thread | all threads | arm64 (Neoverse N2), one thread | all threads |
|---|---|---|---|---|
| `ultrafast` | 1.58 ² | 1.39 ² | 1.21 | 1.14–1.15 |
| `superfast` | 1.04 ² | 0.96 ² | 0.88 | 0.88–0.89 |
| `veryfast` | 0.81 | 0.84 | 0.68–0.69 | 0.70 |
| `faster` | 0.79 | 0.79 | 0.62 | 0.59–0.60 |
| `fast` | 0.79 | 0.77 | 0.60–0.61 | 0.57 |
| `medium` (default) | 0.84 | 0.81 | 0.62 | 0.57–0.58 |
| `slow` | 0.85 | 0.83 | 0.64–0.65 | 0.55–0.56 |
| `slower` | 0.88–0.90 | 0.86–0.88 | 0.67 | 0.57 |
| `veryslow` | 0.68–0.70 | 0.63–0.65 | 0.52 | 0.41 |

² After the version in the other cells (1.70 and 1.45, 1.10 and 1.07 before); best of five.

From `veryfast` on libx264 takes longer, for more bits. With several pictures coded at a time (the table is from before that)
an EPYC 9V45 gave 0.85–0.90 from `veryfast` to `slow` with one thread and 0.72–0.81 with all (before: 0.89–0.95 and 0.78–0.85). Single clips differ: with all threads the two clips with much motion (a crowd, ducks on water) take 0.74 to 1.04
times as long as with libx264 from `veryfast` to `slow`; with one thread up to 1.03 times on the EPYC 9V74 and up to 1.12 times on the 9V45. A video conference takes
0.52 to 0.68 times as long from `faster` to `slow`. `medium -tune psnr` takes 1.22 to 1.29 times as long as libx264 with the same tune on x86-64
(one thread; EPYC 7763 and 9V45).

Speed relative to OpenH264 (same clips, machines and runs; CRF 25 against QP 27, so not at equal quality; geometric mean over the
machines; above 1 is slower), ours / x264:

| | x86-64, one thread | x86-64, all threads | arm64, one thread | arm64, all threads |
|---|---|---|---|---|
| `ultrafast` | 0.95 / 0.56 | 0.77 / 0.53 | 0.83 / 0.69 | 0.64 / 0.55 |
| `superfast` | 1.14 / 1.04 | 0.92 / 0.86 | 0.95 / 1.08 | 0.72 / 0.81 |
| `veryfast` | 1.50 / 1.86 | 1.20 / 1.44 | 1.30 / 1.90 | 0.96 / 1.38 |
| `faster` | 2.49 / 3.14 | 1.88 / 2.37 | 2.12 / 3.41 | 1.44 / 2.41 |
| `fast` | 3.17 / 4.01 | 2.36 / 3.06 | 2.68 / 4.46 | 1.80 / 3.17 |
| `medium` (default) | 3.98 / 4.75 | 2.96 / 3.64 | 3.37 / 5.43 | 2.25 / 3.92 |
| `slow` | 6.29 / 7.38 | 4.67 / 5.63 | 5.44 / 8.44 | 3.44 / 6.19 |
| `slower` | 12.03 / 13.54 | 8.63 / 9.91 | 10.30 / 15.39 | 6.11 / 10.72 |
| `veryslow` | 16.66 / 24.15 | 11.68 / 18.34 | 14.34 / 27.43 | 8.30 / 20.45 |

With 10 bits (High 10) against libx264 with 10 bits at the same preset: bits at equal quality (CRF 18–33, 14 clips reduced to 640x360 and
960x540, PSNR / SSIM), and encoding time as above (geometric mean of five clips in 720p and 1080p at CRF 25):

| | `ultrafast` | `superfast` | `veryfast` | `faster` | `fast` | `medium` | `slow` |
|---|---|---|---|---|---|---|---|
| bits | −35 / −35 % | −14 / −12 % | −5 / −5 % | −1 / −3 % | −3 / +1 % | −7 / −4 % | −11 / −7 % |
| x86-64 (EPYC 7763), one thread / all | 1.84 / 1.63 | 1.21 / 1.05 | 0.98 / 0.94 | 0.90 / 0.83 | 0.87 / 0.78 | 0.94 / 0.84 | 0.98 / 0.90 |
| x86-64 (EPYC 9V74), one thread / all, this version | 1.54 / 1.25 | 0.98 / 0.78 | 0.84 / 0.75 | – | – | – | – |
| arm64 (Neoverse N2), one thread / all | 1.04 / 1.03 | 0.73 / 0.76 | 0.64 / 0.67 | 0.58 / 0.57 | 0.55 / 0.52 | 0.59 / 0.55 | 0.61 / 0.54 |

4:2:2 and 4:4:4 against libx264 in the same format and preset: bits at equal quality (CRF 18–33, 13 clips of these sizes, luma PSNR / PSNR of
all planes / SSIM). Screen content is the weak spot: in 4:2:2 at `medium` that clip needs 9 % (8 bits) and 27 % (10 bits) more than with libx264.

| | `ultrafast` | `superfast` | `veryfast` | `faster` | `fast` | `medium` | `slow` |
|---|---|---|---|---|---|---|---|
| 4:2:2, 8 bits | −35 / −35 / −36 % | −13 / −13 / −11 % | −4 / −5 / −7 % | −1 / 0 / −1 % | −5 / −3 / 0 % | −10 / −7 / −4 % | −12 / −10 / −7 % |
| 4:2:2, 10 bits | −36 / −36 / −37 % | −13 / −13 / −11 % | −3 / −4 / −5 % | 0 / +1 / +1 % | −4 / −2 / +2 % | −8 / −6 / −1 % | −12 / −9 / −4 % |
| 4:4:4, 8 bits | −33 / −41 / −51 % | −10 / −15 / −10 % | −1 / −10 / −12 % | +4 / −1 / −8 % | +1 / −2 / 0 % | −5 / −8 / −9 % | −6 / −11 / −11 % |
| 4:4:4, 10 bits | −34 / −43 / −53 % | −10 / −15 / −10 % | 0 / −9 / −11 % | +4 / −1 / −6 % | +2 / 0 / +2 % | −4 / −7 / −6 % | −5 / −9 / −9 % |

Encoding time against libx264 at the same preset and CRF 25 (`ultrafast` to `slow`, four CPUs, all threads, five clips in 720p and 1080p, 8 bits):

| | CPU | `ultrafast` | `superfast` | `veryfast` | `faster` | `fast` | `medium` | `slow` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4:2:2 | Neoverse-N2 | 1.29 | 1.01 | 0.78 | 0.67 | 0.62 | 0.62 | 0.61 |
| 4:2:2 | EPYC 9V45 | 1.52 ³ | 1.08 ³ | 0.85 | 0.78 | 0.77 | 0.80 | 0.76 |
| 4:2:2 | EPYC 9V74 | 1.39 | 1.05 | 0.85 | – | – | – | – |
| 4:4:4 | Neoverse-N2 | 1.37 | 0.93 | 0.84 | 0.75 | 0.65 | 0.69 | 0.62 |
| 4:4:4 | EPYC 7763 | 1.71 ³ | 1.07 ³ | 0.91 | 0.82 | 0.77 | 0.83 | 0.78 |
| 4:4:4 | EPYC 9V74 | 1.61 | 1.06 | 0.92 | – | – | – | – |
| 4:4:4 | EPYC 9V45 | – | – | 0.94 | 0.86 | 0.78 | 0.84 | 0.74 |
| 4:4:4 | Xeon 6975P-C | – | – | 0.92 | 0.80 | 0.75 | 0.82 | 0.75 |

³ Before these two presets were made faster.

At the same CRF, 4:2:2 and 4:4:4 files of synthetic pictures can be a good deal larger than libx264's, and better: a moving test pattern
in 1080p (`medium`, CRF 23) took 14 % more bits in 4:2:2 and 36 % more in 4:4:4 (4:2:0: 2 %), with 1.4 and 2.0 dB more PSNR. At equal PSNR
(CRF 18 to 33) it took 6 and 8 % fewer. For files of the same size choose a higher `-crf` there.

(The Neoverse-N2 rows are from the version before, which coded one picture after the other.) With one thread 4:4:4 takes 1.07 and 1.02 times as long as
libx264 at `veryfast` and `medium` on the EPYC 9V45. On x86-64 `ultrafast` is slower than libx264
in every format, for about a third fewer bits; `superfast` is about level (0.78 to 1.06 times with all threads of an EPYC 9V74;
0.83 to 0.89 with one thread of a Xeon 6975P-C, where `ultrafast` takes 1.22 to 1.35 times as long). `-preset ultrafast -subq 0` searches
whole samples only: on an EPYC 7763 with all threads it took 1.11 times libx264's time instead of 1.28, with 15 instead of 32 % fewer bits at equal PSNR (4:2:0).
Without the deblocking filter as well (`-x264-params subq=0:no-deblock=1`), which libx264's `ultrafast` does not have either, about 3 % fewer bits are left; on an EPYC 9V74 that
took 0.95 times libx264's time with all threads and 1.08 times the CPU time with one.

**Where it is behind libx264 on x86-64:** `ultrafast` with its defaults (4:2:0: 1.2 to 1.6 times the time with one thread, depending on the processor, 1.2 to 1.4 with four; more in 4:2:2 and 4:4:4), and `superfast` with one
thread, which on some processors takes up to 5 % longer, in 4:2:2 and 4:4:4 up to 15 % (with four 5 to 6 %). With `-b:v` or `-maxrate` pictures are still coded one after the
other, so that more threads help less than at a constant quality.

Lossless files are between 4 % smaller and as large as libx264's at the same preset, on average of five clips (640x360 and 960x540, 4:2:0
with 8 bits, `ultrafast` to `slow`); single clips are up to 4 % larger, and at `ultrafast` 6 %.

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
* **Parallel PNG**: PNG files are compressed in bands on all cores, by a deflate encoder of our own. Files written this way
  carry a small ancillary chunk (`ffBD`) that lets FFFmpeg decode them in parallel too;
  every other PNG reader ignores it.

## Install

**macOS and Linux**

```sh
curl -fsSL --retry 3 https://raw.githubusercontent.com/dogukanerguner/fffmpeg/main/install.sh | sh
```

**Windows** (PowerShell)

```powershell
irm https://raw.githubusercontent.com/dogukanerguner/fffmpeg/main/install.ps1 | iex
```

The installer downloads the prebuilt `fffmpeg` and `fffprobe` of the latest
[release](https://github.com/dogukanerguner/fffmpeg/releases), verifies the SHA-256 checksum and
copies the two binaries to `~/.local/bin` (Windows: `%LOCALAPPDATA%\Programs\fffmpeg\bin`). It does
not use `sudo` or administrator rights and does not edit your `PATH`; if the directory is not on it,
the installer prints the line to add. Set `FFFMPEG_VERSION=v0.1.1` to install a specific release and
`FFFMPEG_INSTALL_DIR=/some/dir` to choose the directory. You can also download the archive for your
platform from the release page and check it against `SHA256SUMS` yourself. A system without `curl`
(Alpine) can use `wget -qO- https://raw.githubusercontent.com/dogukanerguner/fffmpeg/main/install.sh | sh`.

**Other ways to install the same prebuilt binaries**

| | Command | Notes |
|---|---|---|
| Homebrew (macOS, Linux) | `brew install dogukanerguner/fffmpeg/fffmpeg` | Installs in seconds, nothing is compiled. `brew install dogukanerguner/fffmpeg/fffmpeg-source` builds from source instead (several minutes) and adds the SVT-AV1 encoder. |
| Scoop (Windows) | `scoop bucket add fffmpeg https://github.com/dogukanerguner/fffmpeg`<br>`scoop install fffmpeg/fffmpeg` | Or without a bucket: `scoop install https://raw.githubusercontent.com/dogukanerguner/fffmpeg/main/bucket/fffmpeg.json` |
| cargo-binstall | `cargo binstall --git https://github.com/dogukanerguner/fffmpeg fffmpeg` | Downloads the release archive of the version in `Cargo.toml` on `main`; when that version has no release yet, cargo-binstall compiles from source instead. |
| Debian / Ubuntu | `sudo apt install ./fffmpeg_<version>_amd64.deb` (or `_arm64.deb`) | 0.2.0 and later. Download the file from the release page. Installs to `/usr/bin`. Needs glibc 2.28 (Debian 10, Ubuntu 20.04, or later). There is no apt repository: updates are a new download. |
| Fedora / RHEL / openSUSE | `sudo dnf install ./fffmpeg-<version>-1.x86_64.rpm` (or `.aarch64.rpm`) | 0.2.0 and later. Same contents and limits as the `.deb`. No yum repository. |
| Container | `docker run --rm -v "$PWD":/work ghcr.io/dogukanerguner/fffmpeg -i in.mp4 out.webm` | 0.2.0 to 0.8.0; later versions are not pushed to the registry (build it from `packaging/docker`). amd64 and arm64; holds the two static binaries and nothing else (no shell). `fffprobe`: add `--entrypoint fffprobe`. |

The crates are not on crates.io (`cargo install fffmpeg` does not work; use the `--git` forms on this
page), and FFFmpeg is not in homebrew-core, the Scoop main bucket, winget's community repository or
any distribution's package repository. A winget manifest is kept in `packaging/winget` and is checked
in CI with `winget validate` and a local `winget install --manifest`, but it has not been submitted.

| Platform | Requirements | Not in the prebuilt binary (needs a source build) |
|---|---|---|
| macOS, Apple Silicon | macOS 11 or newer (run on 15 and 26 only) | SVT-AV1, libx264 |
| macOS, Intel | macOS 11 or newer (hardware encode not verified) | SVT-AV1, libx264 |
| Linux x86-64 | glibc 2.28 or newer (Debian 10, RHEL / Alma / Rocky 8, Ubuntu 20.04, and later) | SVT-AV1, libx264; no hardware codecs, so no HEVC encoder and no ProRes |
| Linux AArch64 | glibc 2.28 or newer | SVT-AV1, libx264; no hardware codecs, so no HEVC encoder and no ProRes |
| Linux x86-64 / AArch64, static | none: any Linux, including Alpine (musl) and distributions older than the ones above. 0.2.0 and later | SVT-AV1, libx264; no hardware codecs, so no HEVC encoder and no ProRes |
| Windows x86-64 | no Visual C++ runtime needed (tested on Windows Server 2022 / 2025 only) | SVT-AV1, libx264; no hardware codecs, so no HEVC encoder and no ProRes |
| Windows ARM64 | none; there is no native build: the installer and Scoop install the x86-64 build, which Windows runs under emulation (tested on the Windows 11 ARM CI machine) | as Windows x86-64 |

The binaries depend on nothing but the operating system (on Linux only glibc, on macOS only system
frameworks). On Linux the installer picks the build by itself: the glibc build where glibc is 2.28 or
newer, the static build (`*-unknown-linux-musl`, linked statically, with the mimalloc allocator;
as fast as the glibc build on AArch64, up to 19% slower on x86-64 in our checks) everywhere else; `FFFMPEG_LIBC=musl` or `=gnu` overrides the choice. glibc 2.28 is a real limit: the
glibc build does not start on glibc 2.27 (Ubuntu 18.04), which CI checks along with the installer
on Debian 10 to 13, Ubuntu 20.04 to 24.04, Alma 8, Rocky 9, Fedora, openSUSE Leap, Amazon Linux,
Arch and Alpine.

Two encoders are left out of the prebuilt binaries on every platform:

* **SVT-AV1** (`libsvtav1`): it is linked from a shared library that a clean machine does not have.
  The prebuilt binaries encode AV1 with rav1e, which is much slower. (The Homebrew formula
  `fffmpeg-source` links Homebrew's SVT-AV1.)
* **x264** (`libx264`): libx264 is GPL and the prebuilt binaries are MIT / Apache-2.0. They encode
  H.264 with the native encoder `libfffh264`. **If you need libx264 output (for example byte-identical streams to
  ffmpeg's), build from source** on a machine that has x264 installed. In a build without it,
  `-c:v libx264` is still accepted so existing command lines run: it encodes with `libfffh264`,
  whose `-preset` and `-crf` values mean what they mean with x264 on average (measurements and
  differences are in the section on `libfffh264`), prints a warning that says so, and `-encoders`
  lists the name as "accepted name, served by …". On macOS the hardware encoder
  (`-c:v h264_videotoolbox`) needs far less CPU time; releases up to 0.4.0 used it there when no encoder was named.
* **HEVC encoding is Apple's hardware encoder, or nothing.** On macOS `-c:v libx265` and `-c:v hevc` run
  `hevc_videotoolbox` with constant quality (`libx265` with a warning): 1.28 and 1.77 times the size of x265's default on
  two test clips, at 0.5 dB less and 2.6 dB more. On Linux and Windows both names are an error (`Unknown encoder`): there is no HEVC
  encoder in this project.

Other CPU architectures (32-bit x86 and ARM, RISC-V, ...) and other operating systems (the BSDs,
Android) have no prebuilt binary; build from source there.

**From source**

```sh
cargo install --git https://github.com/dogukanerguner/fffmpeg fffmpeg
```

This needs a Rust toolchain, a C/C++ compiler and, on x86-64, [`nasm`](https://nasm.us), and installs `fffmpeg` and `fffprobe` to
`~/.cargo/bin`. A source build picks up SVT-AV1 4.x and x264 when they are installed
(`brew install svt-av1 x264`, or your distribution's development packages).

## Building

```sh
cargo build --release            # everything (needs a C/C++ compiler, and nasm on x86-64)
cargo build --release --no-default-features --features native   # only the code in this repository
```

The binaries are `target/release/fffmpeg` and `target/release/fffprobe`.

Feature groups of the `fffmpeg` crate:

| Feature | Default | Contents |
|---|---|---|
| `native` | ✓ | All containers, filters and the codecs implemented in this repository |
| `bridges` | ✓ | Third-party codec libraries (Symphonia, Opus, MP3, Vorbis, OpenH264, rav1e, rav1d, SVT-AV1 and libx264 if installed, WebP) |
| `hardware` | ✓ | VideoToolbox / AudioToolbox on macOS (compiles to nothing elsewhere) |
| `asm` | ✓ | The x86-64 assembly of rav1e and rav1d; needs `nasm` there, nothing on other processors |
| `vpx-experimental` | – | Software VP8 / VP9 decoders. Off by default: the two backing crates are very new and have not been audited |

Development happens on macOS / Apple Silicon. Linux and Windows are built in CI; the
hardware codecs are macOS-only, so on other platforms H.264 is decoded by the native decoder and
encoded by the native encoder (or libx264 when it is linked), HEVC is decoded by the native decoder, and there is no HEVC encoder and no ProRes codec yet.

SIMD: on AArch64 the NEON kernels are compiled in unconditionally. On x86-64 the binary
is built for the baseline (SSE2) and carries SSSE3, SSE4.1 (+PCLMULQDQ) and AVX2 versions
of the kernels; the best tier the CPU supports is detected once at start-up, so one
binary runs on any x86-64 machine and no `-C target-cpu` flag is needed. All tiers
produce identical output. `FFFMPEG_SIMD=scalar|sse2|ssse3|sse4.1|avx2` caps the tier
(for debugging, or to reproduce what an older CPU runs). The bundled OpenH264 builds its
x86 assembly when `nasm` is on the PATH; that of rav1e and rav1d is part of the default
features, so an x86-64 build stops with a message when `nasm` is missing. To build without it
(AV1 then decodes about three times slower):
`cargo build --release --no-default-features --features native,bridges,hardware,network`.

## Testing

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

### Command-line compatibility corpus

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
| `corpus-r13.txt`: reading ASF, sources of colours, 24-bit PCM in program streams, MPEG-2 in Matroska | 19 | 19 |
| `corpus-r14.txt`: MPEG-4 part 2 video in AVI, MP4 and Matroska | 9 | 9 |
| `corpus-order.txt`: the order of packets in the file with several inputs | 18 | 18 |
| `corpus-sync.txt`: `-fps_mode` and encoder time stamps of sources with jumps and gaps | 60 | 60 |
| `corpus-encoders.txt`: ALAC, AC-3, FFV1, MP2 | 45 | 45 |

For 17 of the passing rows the reference build of ffmpeg lacks an encoder (libvorbis, libwebp); there
the corpus only checks that FFFmpeg runs the command.

`crates/fffmpeg/tests/dropin.txt` holds a smaller set with ffmpeg's output written down, which runs with
`cargo test` and needs no ffmpeg.

## Benchmarks

See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for the full, generated table (machine,
versions, wall-clock, CPU time, output size and a correctness check per job).

Measured on an Apple M5 (10 cores) against ffmpeg 8.1.2, best of 15 alternating runs.
The machine was not idle, and rows moved by up to about ±15 % between two full runs
(short jobs by more), so treat differences smaller than that as a tie.

**The numbers below are from one Apple Silicon machine; x86-64 differs, most of all in H.264 decoding, whose clip here is a static test pattern.** The same benchmark runs on GitHub's Linux runners through the `Bench`
workflow (`.github/workflows/bench.yml`); the full tables are checked in:

| Machine | ffmpeg | Jobs | ≥10 % faster | within ±10 % | ≥10 % slower | Geometric mean |
|---|---|---|---|---|---|---|
| Apple M5, macOS ([table](docs/BENCHMARKS.md)) | 8.1.2 | 37 | 32 | 5 | 0 | 1.89× |
| Intel Xeon Platinum 8573C, 4 vCPU, Linux x86-64 ([table](docs/BENCHMARKS-linux-x86_64.md)) | 8.0.1 | 80 | 77 | 3 | 0 | 1.79× |
| Neoverse-N2, 4 vCPU, Linux AArch64 ([table](docs/BENCHMARKS-linux-aarch64.md)) | 8.0.1 | 80 | 80 | 0 | 0 | 2.18× |

The Linux tables have more jobs than that of the M5, among them 18 that decode H.264 and H.265 clips of camera pictures.
(GitHub assigns the CPU model per run, so compare ratios, not seconds, between runs. Best of 5 runs. The two Linux tables
are of the code of 0.8.0 one merge before the release, which added no change to what they measure. The rows "to a file"
and "no file" of a job are twins; only the first counts in the sums.)
**The three ties on x86-64 are H.265 decoding jobs** (1.07–1.08×). H.265 decoding on x86-64 depends on the processor: the run
for 0.7.1 got a Xeon 8370C and was level with ffmpeg in seven such jobs (0.97–1.07×), AMD EPYC runners gave 1.12–1.17×.
MPEG-2 is 1.1–1.7× on x86-64 in this run and 1.2–2.0× on AArch64.
**Corrections in 0.7.1:** the row "WAV 44.1k → 48k resample" of earlier tables did not resample (its input was 48 kHz
already). The PSNR figures of the MJPEG and SVT-AV1 rows were computed against the wrong pictures. Every job is now
checked for doing what its label says, and one that does not gets no ratio.

**The closest jobs on x86-64:**

| Job | ffmpeg 8.0.1 | FFFmpeg | Speed-up |
|---|---|---|---|
| H.265 decode → null, camera: crowd run 1080p50, 10-bit CRF 25 (all cores) | 5.015 s | 4.694 s | 1.07× |
| H.265 decode → null, camera: crowd run 1080p50, 10-bit CRF 25 (one thread) | 11.246 s | 10.503 s | 1.07× |
| H.265 decode → null, camera: crowd run 1080p50, 8-bit CRF 25 (all cores) | 4.455 s | 4.108 s | 1.08× |
| H.265 decode → null, camera: crowd run 1080p50, 8-bit CRF 25 (one thread) | 9.692 s | 8.765 s | 1.11× |
| H.265 decode → null, camera: rush hour 1080p25, 8-bit CRF 25 (one thread) | 8.116 s | 7.237 s | 1.12× |
| H.265 decode → null, camera: rush hour 1080p25, 10-bit CRF 25 (one thread) | 10.133 s | 9.008 s | 1.12× |
| H.265 decode → null, camera: rush hour 1080p25, 10-bit CRF 25 (all cores) | 4.304 s | 3.804 s | 1.13× |
| → MPEG-2 q=4, camera: crowd run 1080p50 (one thread) | 2.179 s | 1.925 s | 1.13× |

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
and the audio resampler; SSE2 / SSSE3 / AVX2 picked at run time, see [Building](#building))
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

## Known limitations

This list is long on purpose.

**Missing entirely**

* Network protocols: `rtmp(s)://`, `rtsp(s)://`, `rtp://`, `srtp://`, `srt://`, `http(s)://`, `udp://`, `tcp://` and `unix:` work for
  input and output, `icecast://` and `-f whip` (WebRTC) for output, `-f whep` for input (see the sections above). Everything else is missing: no
  SRTP with `rtsp://`, no `rist://`, no MPEG-DASH (`.mpd`) input, no SAMPLE-AES / DRM, no HTTP/2.
* Devices: no camera, microphone or screen capture.
* Codecs: no HEVC encoder in software, and of H.265 no 14 and 16 bits, no screen content and
  scalable extensions; no ProRes or VP8/VP9 *software* codecs; no MPEG-4 part 2 video
  encoder, no DTS / TrueHD audio codecs (those streams can be copied, not transcoded);
  E-AC-3 enhanced coupling is not supported (as in ffmpeg), and the E-AC-3 encoder always writes six blocks per
  frame, so it refuses the bit rates above 2048 words per frame that ffmpeg reaches with shorter frames;
  no VP8/VP9 encoder; no HE-AAC encoder, and no down-sampled SBR in the HE-AAC decoder;
  FFV1 has no version 4 (experimental in ffmpeg), no two-pass
  statistics and no 32-bit or float formats; its frames are all reported as key pictures.
* Bitmap subtitles (DVD, PGS, DVB) can be copied but not rendered or converted; there is no `subtitles`/`ass` burn-in filter.
* `-hwaccel` only knows `none` and `videotoolbox` / `auto` (macOS). H.264 is decoded in software by default, as in ffmpeg;
  HEVC (unless `-c:v hevc` is given before `-i`), AV1 where the Mac has a decoder for it (unless `-c:v libdav1d` or `av1`) and
  ProRes use VideoToolbox; the "Stream mapping" lines name the decoder. There is no hardware path on Linux or Windows.
* Filter timeline editing (`enable=`), `sendcmd`, `zmq`, and several hundred of ffmpeg's less common filters.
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
* **Missing encoders that scripts ask for by name**: `libvpx` / `libvpx-vp9`,
  `mpeg4`, `dnxhd`, software `prores`. The exit status and message are ffmpeg's for a missing
  encoder (status 8, "Encoder not found").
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
  copy with `-t` takes for B pictures), and there is no ProRes, DNxHD, DV, JPEG 2000 or FFV1 in MXF yet.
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
