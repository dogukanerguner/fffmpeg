# Command line

Every option FFFmpeg takes, the native H.264 encoder `libfffh264` and its measurements, streaming outputs.

[← README](../README.md)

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

#### Exact cuts without encoding everything (`-c:v smart`)

```sh
fffmpeg -ss 1:23.4 -to 4:56.7 -i in.mp4 -c:v smart -c:a copy out.mp4
```

An H.264 or H.265 stream can only be copied from a keyframe on, so `-c copy` starts too early and an exact cut has
to encode the whole part. `-c:v smart` is as exact as an encode but copies every group of pictures it can. It decodes and encodes,
with `libfffh264` or `libfffh265`, only the pictures between the start and the next keyframe, and the last few where a B picture in front
of the end needs one behind it. ffmpeg has no counterpart.

* The pictures are those of `ffmpeg -ss … -to … -i in -c:v libx264`. Their times are the source's, to about a millisecond; ffmpeg moves the first
  picture to the next step of the frame rate, so the two can differ by part of a picture's length. Copied pictures are the source's, bit for bit. **The pictures
  coded anew are not lossless**: in 1080 of them from five 720p and 1080p camera clips the PSNR against the source's decoded pictures was 46.5 dB on average and 41.3 dB for the worst.
  `-crf` (default 13) and `-preset` (default `faster`) apply to them; `-g` is ignored. They take 2 to 4 times as many bytes as the source's pictures around them,
  because they are coded much finer than the source was. A coarser setting taken from the source's own quantisers was tried and is not used: sources with the
  same quantiser but from different encoders needed very different settings. `-bf 2` allows B pictures where the source has them: about a fifth fewer bytes, and the
  worst picture up to 2 dB lower.
* `-ss`, `-t` and `-to` may stand in front of the input or behind it. Behind it, the part is `[ss, ss + t)` to the exact time; ffmpeg rounds
  to steps of the frame rate and may have one picture more or less when a point does not lie on a picture.
* The log says what was done: `smart cut: 645 pictures copied (…), 87 coded anew in 2 parts (…)`.
* Time, on an Apple M5 that was busy with other work (load 5 to 32), median of 5 runs with the tools taking turns. Both files are a 1080p camera clip
  repeated, with a keyframe every 2.4 s and every 4.8 s, and no cut point is a keyframe. x264 is `ffmpeg -c:v libx264 -preset medium -crf 18 -c:a copy`; the results of both have the same number of pictures:

  | Clip | `-c:v smart` | CPU | Size | Coded anew | ffmpeg, x264 | CPU | Size |
  |---|---|---|---|---|---|---|---|
  | 30 s of 10 min, 50 frames/s, 24 Mb/s | 0.38 s | 2.2 s | 95.6 MB | 23 of 1500 | 25.6 s | 188 s | 128.3 MB |
  | 5 min of the same file | 0.95 s | 2.3 s | 920.4 MB | 23 of 15000 | 222.8 s | 1801 s | 1248.6 MB |
  | 30 s of 60 min, 25 frames/s, 4.5 Mb/s | 0.83 s | 6.3 s | 22.9 MB | 89 of 750 | 11.8 s | 91 s | 25.3 MB |
  | 5 min of the same file | 0.91 s | 5.9 s | 178.3 MB | 87 of 7500 | 102.5 s | 889 s | 246.4 MB |

  A second measurement with another clip (60.4 s of 10 min, 1080p25, 4.5 Mb/s, median of 3 runs): `smart` 0.30 s, ffmpeg with libx264 `medium` 25.2 s,
  with `ultrafast` 3.4 s, with `h264_videotoolbox` and hardware decoding 6.0 s.

  `ffmpeg -c copy` needs 0.05 to 0.62 s for these, but its files begin 1.3 to 1.9 s before the start point.
* The new pictures have parameter sets of their own beside the source's. Where the stream goes from one encoder to the other, the packet
  has the sets in front of its slices; nothing else in a copied packet changes. The results were decoded with ffmpeg and with
  our own decoder, and those in 8-bit 4:2:0 also with ffmpeg's VideoToolbox decoder and with AVFoundation, which QuickTime Player uses. Browsers, televisions and set-top players have not been tried.
* Input: H.264 in progressive frames, 8 or 10 bits, 4:2:0, 4:2:2 or 4:4:4, from MP4, MOV, Matroska, FLV or MPEG-TS. Output: MP4, MOV,
  Matroska, MPEG-TS and FLV were checked over all test streams; HLS, DASH, segments, AVI, NUT and raw H.264 with one stream each.
* **H.265** works the same way, with the same options. What is different:
  * `-crf` is 15 and `-preset` `superfast` unless given. In cuts of four 1080p and 720p camera clips (x265 `medium`, CRF 23; 45 to 54 new pictures each) the worst
    new picture had 41.2 to 51.4 dB PSNR and the mean was 42.3 to 53.4 dB. `faster` gives about 0.5 dB more for 5 to 16 % more bytes.
  * Open groups of pictures, which x265 makes by default, are copied too. Only the pictures shown just in front of the first copied keyframe are coded anew, if
    what they refer to is not copied. Such a keyframe then says in its header that nothing in front of it is needed (BLA in place of CRA); this is the only change to copied pictures.
  * Profile, level, picture buffer, size of the coding tree blocks, colours, mastering display and MaxCLL of the new pictures are the source's. Closed captions, HDR10+ and the
    metadata of Dolby Vision (profiles with one layer) go along with the picture they belong to and are not computed anew. Dolby Vision with a second layer is refused.
  * The track keeps the source's tag. Both kinds of parameter sets are in the description of the track, and also in the stream where the encoder changes. For Apple's players the tag has to be `hvc1`:
    `-tag:v hvc1` if the source has `hev1`.
  * 60.4 s out of 6 min, 1080p25, 3.2 Mb/s, x265 `medium` with a keyframe every 3.6 s (one clip, median of 3 runs, tools taking turns, Apple M5 in use by other work): `smart` 0.60 s, with 27 of 1510 pictures
    coded anew; ffmpeg with libx265 `medium` CRF 23 59.6 s, with `ultrafast` 16.4 s, with `hevc_videotoolbox` and hardware decoding 6.0 s.
  * Checked with ffmpeg's software decoder, our decoder and VideoToolbox's hardware decoder. Browsers, televisions and set-top players have not been tried.
  * The boxes of MP4 and MOV with HDR10 data (`mdcv`, `clli`) are written if the source has them in its container; what is only in the stream itself stays there. Those of Dolby Vision
    (`dvcC`, `dvvC`) need `-strict unofficial` and MP4, as in ffmpeg.
  * Input and output: MP4, MOV, Matroska and MPEG-TS; 4:0:0 to 4:4:4, 8 to 12 bits, progressive.
* Sound is a stream of its own: `-c:a copy` cuts at the audio packet, as in ffmpeg.
* Streams that cannot be copied are encoded as a whole, with a message; see [Known limitations](LIMITATIONS.md).

**Joining files or parts of files.** A concat list with `inpoint` and `outpoint`, as ffmpeg's `-f concat` has it, is cut at the exact pictures and copied otherwise:

```sh
printf "file a.mp4\ninpoint 1.3\noutpoint 8.1\nfile b.mp4\ninpoint 2.1\noutpoint 9\n" > list.txt
fffmpeg -f concat -i list.txt -c:v smart -c:a copy out.mp4
```

* The files may come from different encoders. Where their parameter sets have the same numbers, those of the later files get new ones,
  in the sets and in the headers of the copied slices; the coded pictures stay as they are.
* H.265 files with different sizes of coding tree blocks are joined with a warning: Apple's hardware decoders do not take such a stream.
* All files need the same picture size, sample format and depth, and at least the streams of the first. Otherwise the command ends with a message that names the
  file, before anything is written. Different colour descriptions or pixel shapes give a warning.
* A copied audio packet belongs to the entry that its middle lies in.
* Points are given in the list: `-ss`, `-t` and `-to` and options that change the times are refused with a list.

**Filters on a part of the time.** Filters that say when they are on (`enable=`), and `fade` with times, change only the pictures they are on for:

```sh
fffmpeg -i in.mp4 -c:v smart -vf "movie=logo.png[l];[in][l]overlay=20:20:enable='between(t,60,65)'" -c:a copy out.mp4
fffmpeg -i in.mp4 -c:v smart -vf "fade=in:st=0:d=1,fade=out:st=58:d=2" -c:a copy out.mp4
```

* Coded anew are the pictures from the first changed one to the next IDR picture (H.265: the next keyframe), for they are predicted from each other. With keyframes 5 s apart, a
  logo for 2 s may mean 5 s of new pictures. For long ranges an encoder gives a smaller file.
* The filters have to make one picture of one picture and know nothing of the others: `drawtext`, `drawbox`, `overlay`, `fade`, `eq`, `hue`, `negate`, `curves`, `delogo`,
  blurs and similar ones. Filters that are always on, that look at several pictures (`tmix`), change the size or go by the picture number `n` are refused.
* A second video or picture comes from `movie=` in the graph; `-filter_complex` is not supported. The output ends with the input, however long a `movie` is.

Time of both, on an Apple M5 that was busy with other work (load 20 to 33), median of 3 runs with the tools taking turns, 1080p25 camera clip with a keyframe every 4.8 s:

| Job | `-c:v smart` | Size | ffmpeg, x264 `medium` CRF 18 | Size | ffmpeg, x264 `ultrafast` CRF 18 | Size |
|---|---|---|---|---|---|---|
| A logo for 5 s of 60 s | 3.6 s | 46.6 MB | 54.5 s | 48.3 MB | 4.6 s | 115.8 MB |
| Two parts joined, 46 s | 2.6 s | 36.0 MB | 28.0 s | 38.7 MB | 3.3 s | 91.7 MB |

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

**`-guided auto`** (off by default) is for transcodes from H.264 to H.264 at the same size: the decoder hands the
source's motion vectors, partitions, references, skips and picture types to the encoder, which starts its search from
them. The source's picture types are taken only where its quantiser is coarser than the new one by at least what
its structure costs more. With a filter that changes the pictures, and for sources that are not H.264, it does nothing.

Measured on 18 sources that were not used in making it (x264 with four kinds of settings, VideoToolbox, `libfffh264`;
832x480 to 1920x1080, 48 to 60 pictures each, two with 10 bits) at CRF 20, 24, 28 and 32, one thread, against the same
encoder without it. Quality is measured against the decoded source:

| | instructions, median (range) | bits at equal PSNR, median (worst clip) |
|---|---|---|
| `slow` | 0.84× (0.53–1.00) | −2.5 % (−0.4 %) |
| `medium` | 0.90× (0.66–1.02) | −2.8 % (+1.5 %) |
| `veryfast` | 1.04× (0.90–1.31) | −2.8 % (−0.4 %) |

So it saves time with `medium` and slower and none with `veryfast`, and hardly any for sources without B pictures. Two of the
216 single points were worse by more than 2 %: +6 % and +7 % bits at equal PSNR. **The same CRF does not give the same file size**: next
to a coarse source the pictures come out up to 3 dB closer to it, in files from half as large to 42 % larger. With `-b:v` the picture types are the
encoder's own, and seven clips with `medium` took 0.87–1.03× the instructions and 0 to 1.7 % fewer bits.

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

(These tables were measured with 1.2.0; the quantisers have changed a little since.)

**Graphics** (33 clips that were never coded before: test patterns, moving text, stills with zoom and pan, rendered films; 720p and 1080p, CRF 15–31), against libx264 at the same preset, luma PSNR / SSIM:

| | `veryfast` | `faster` | `medium` | `slow` |
|---|---|---|---|---|
| mean | −8 / −3 % | −5 / −1 % | −10 / −9 % | −12 / −12 % |
| clips that need over 5 % more by SSIM | 5 | 8 | 3 | 3 |

At the same CRF the files are smaller than libx264's (17 % with `faster`, 24 of the clips) and the PSNR 0.5 dB and the SSIM a little lower; a CRF about one lower gives the same quality. The weak spots: large black and white cells
that stand still between changes (43 to 82 % more bits, though with little loss in either), and one cartoon with `veryfast` (20 %).

The table is from before the changes for gradients. The first, for those that move, was measured with clips of its own (720p gradients, CRF 15–31, against libx264, PSNR / SSIM):

| | `medium` before | `medium` | `slow` before | `slow` |
|---|---|---|---|---|
| 5 gradients coded once, after the last change | +30 / +23 % | −15 / −18 % | +24 / +18 % | −12 / −15 % |
| the worst by each measure | +43 / +36 % | −9 / −6 % | +44 / +30 % | −3 / −9 % |
| a circular gradient used while tuning | +98 / +83 % | +18 / +21 % | +91 / +78 % | +17 / +20 % |

At the same CRF these five streams were 58 to 75 % smaller than libx264's, with 1.6 to 5.9 dB less PSNR (`medium`, CRF 23), and showed blocks. Since then a picture that is a gradient without dither is recognised and coded finer
(from `veryfast` on). Measured at CRF 18, 23 and 28 against libx264 at the same preset and CRF, with 14 clips used while tuning and 6 coded once afterwards (bits at equal PSNR / SSIM against libx264 at CRF 13–43):

| | `faster` | `fast` | `medium` | `slow` |
|---|---|---|---|---|
| 14 clips: luma PSNR at the same CRF, mean / worst | −0.11 / −0.97 dB | −0.29 / −0.97 dB | −0.17 / −0.92 dB | −0.19 / −0.99 dB |
| 14 clips: bytes at the same CRF | −14 % | −18 % | −10 % | −8 % |
| 14 clips: bits at equal quality | −12 / −9 % | −14 / −12 % | −8 / −5 % | −5 / −1 % |
| 6 new clips: luma PSNR at the same CRF, mean / worst | −0.15 / −0.86 dB | −0.25 / −0.80 dB | −0.34 / −1.14 dB | −0.44 / −1.24 dB |
| 6 new clips: bytes at the same CRF | −13 % | −12 % | −10 % | −9 % |
| 6 new clips: bits at equal quality | −12 / −7 % | −10 / −8 % | −6 / −3 % | −3 / 0 % |

Circular gradients that turn around their centre are the weak spot: one of the new clips needs 28 to 42 % more bits than libx264 at equal PSNR, and the circular one of the table above 78 % more (`medium`). Gradients with dither or grain, as in the backgrounds of
many films, are not treated this way: there the PSNR at the same CRF is between 0.7 dB below and 0.1 dB above libx264's, but errors of the mean over 16x16 samples in smooth areas are 1.4 to 2.9 times as large (`medium`, 5 films), and at high contrast larger steps show. A lower CRF helps. Coding a gradient takes 1.9 times the instructions of before with `medium` and 1.5 times with `faster` (6 clips).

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

#### H.265 encoding (`libfffh265`)

FFFmpeg has its own H.265 encoder, written in Rust from the public specification (no C, no code of another encoder). It is
the default for H.265 on all systems from 1.6.0 on: `-c:v hevc` selects it as it selects libx265 in an ffmpeg that has that library, and files with the ending `.hevc`, `.h265` or `.265` get it without a name.
`-c:v libx265` selects it as well, with a line in the log that says so, and so does `-c:v h265`, a name that ffmpeg does not know. The hardware encoder of a Mac is used where it is named: `-c:v hevc_videotoolbox`.
It takes the options of libx265:

```sh
fffmpeg -i in.mov -c:v libx265 -preset medium -crf 26 -tag:v hvc1 -c:a aac out.mp4
fffmpeg -i in.mov -c:v libx265 -b:v 3M -maxrate 4M -bufsize 6M -x265-params keyint=100:aq-strength=0.8 out.mkv
```

* **Quality and rate:** `-crf`, `-qp`, `-b:v`, `-maxrate` with `-bufsize`, `-pass 1` / `-pass 2`. The same CRF gives about the quality of libx265 with the same preset (see the table). Second passes of four clips of 2 to 4 seconds
  were between 0.2 % below and 3.5 % above the rate.
* **Presets** `ultrafast` to `placebo`, **tunes** `psnr`, `ssim`, `grain`, `fastdecode`, `zerolatency`, `animation`. `-threads`; the stream does not depend on their number.
* **Structure:** `-g`, `-keyint_min`, `-bf`, `-refs`, `-force_key_frames`, `-flags +cgop`; and from `-x265-params` what has a counterpart here, such as `ctu`, `qg-size`, `aq-strength`, `cutree`, `deblock`, `sao`, `master-display`, `max-cll`, `mcstf`.
  Noise is taken out of the pictures that others are predicted from, which libx265 does only with `mcstf=1`; `mcstf=0` and `-tune grain` switch it off.
  This is for noise that is hardly seen. Stronger noise and film grain stay. With both kinds added to two clips that the encoder was not tuned on, pictures had about as much fine detail as with libx265 at the same size (91 to 102 % at `slow`, 97 to 98 % on
  average), in fewer bits at equal quality by PSNR, SSIM and VMAF: 25, 26 and 29 % at `medium`, 16, 13 and 10 % at `slow`. That takes 1.1 to 1.5 times libx265's processor cycles. `-tune grain` keeps more of it.
* **Formats:** 4:2:0, 4:2:2, 4:4:4 and gray with 8, 10 and 12 bits (`yuv420p`, `yuv422p10le`, `gray12le` ...), up to 8192x4320.
* **Lossless:** `-x265-params lossless=1`. The first 12 pictures of three clips (two from cameras, motion graphics) took 1 to 3.5 % fewer bytes than with libx265 (`medium`).
* **Messages:** `-x265-params hash=1` (MD5; 2 CRC, 3 checksum) lets decoders check every picture, `hrd=1` with `-maxrate` and `-bufsize` describes the buffer and when pictures leave it,
  `interlace=tff` or `bff` marks a stream whose pictures are fields, `aud=1` separates access units.
* **Texture:** blocks with grain, water or leaves keep more of it than the smallest error would leave. `-x265-params psy-rd=` (2 by default) and `psy-rdoq=` (1) say how much; `-tune psnr` and `-tune ssim` switch both off.
* **Without effect**, with a warning: among others `rd`, `subme`, `slices`, `intra-refresh`. Closed captions (`-a53cc`) and user data (`-udu_sei`) of the source are not carried over.
* **Exit statuses** were compared with ffmpeg's for 241 sets of options; four differ: `-tag:v abcd`, `-threads -1`, `eob=1` in `-x265-params` (ffmpeg fails while it encodes), and pictures of less than 16 samples across or down, which libx265 refuses and FFFmpeg encodes.

Against libx265 4.2 in ffmpeg at the same preset, one thread, CRF 20, 25, 30 and 35: eight clips of 60 pictures (four from cameras, two films, slides, motion graphics) on an Apple M5; for `slower` and `veryslow`
four clips of 30 pictures. Bits at equal quality (BD-rate), and processor cycles:

| Preset | PSNR, luma | PSNR, all planes | SSIM | VMAF | cycles |
|---|---|---|---|---|---|
| `ultrafast` | −37.2 % | −37.6 % | −49.2 % | −39.3 % | 0.91× |
| `superfast` | −27.9 % | −28.7 % | −36.4 % | −27.0 % | 0.97× |
| `veryfast` | −31.6 % | −31.0 % | −33.4 % | −33.5 % | 0.81× |
| `faster` | −31.7 % | −31.1 % | −33.9 % | −33.5 % | 0.87× |
| `fast` | −31.2 % | −31.3 % | −32.3 % | −32.0 % | 0.76× |
| `medium` | −29.4 % | −28.9 % | −32.7 % | −31.3 % | 0.84× |
| `slow` | −22.0 % | −22.7 % | −25.3 % | −19.1 % | 0.60× |
| `slower` ¹ | −11.8 % | −13.5 % | −18.4 % | −8.3 % | 0.20× |
| `veryslow` ¹ | −10.4 % | −12.2 % | −17.4 % | −7.1 % | 0.16× |

¹ Measured with version 1.6.0.

The encoder was tuned on these clips. Seven others that it was not tuned on (PSNR of all planes, SSIM, VMAF):
`superfast` −23.8, −28.9 and −24.8 % (1.6.0); `medium` −25.5, −25.9 and −27.7 %; `slow` −16.5, −15.3 and −12.0 %. It was ahead on every clip by every measure; least at `medium` with 10.3 %, at `slow` with about 1 % (water, VMAF).
Against libx265 with `-tune psnr` or `-tune ssim` the gain is smaller, and at `slow` two of three camera clips were up to 3.2 % behind by VMAF.
From `slow` on the gain is small for water and traffic by VMAF, and at `slower` and `veryslow` one traffic clip needs more bits than with libx265 by that measure.

Elapsed time with all ten cores, the whole command against ffmpeg's, best of three rounds in turn with little else running, CRF 26, version 1.6.0:

| Preset | traffic, 1080p | crowd, 720p50 | motion graphics, 1080p | four people, 720p |
|---|---|---|---|---|
| `ultrafast` | 0.86× | 0.91× | 0.97× | 0.80× |
| `superfast` | 0.86× | 1.02× | 1.05× | 0.85× |
| `veryfast` | 0.77× | 0.83× | 0.82× | 0.69× |
| `medium` | 0.86× | 0.88× | 0.82× | 0.82× |
| `slow` | 0.63× | 0.80× | 0.47× | 0.50× |

**Where libx265 is better:** pictures that alternate, such as a pattern that is inverted from picture to picture, and checkerboards of large squares, which it codes without loss in some hundred bytes fewer.
With a buffer of a few kilobytes or a fraction of a second, 7 of 950 random cases had pictures late where libx265's came in time or less late.

**Checked** with 3650 random sets of contents, formats and options ([hevcenc-fuzz.py](../scripts/hevcenc-fuzz.py)): the pictures have the hash that the encoder wrote, and the stream is the same with one thread and with many.
ffmpeg's own software decoder shows wrong pictures for some streams with `ctu=16` and with 12 bits near QP 51, also for those of libx265. No one but the authors has judged the pictures by eye.

#### VP9 encoding (`libfffvp9`)

FFFmpeg has its own VP9 encoder, written in Rust from the public specification of the format (no C, no code of another encoder). It is
the default for VP9 and WebM. `-c:v libvpx-vp9` selects it as well, with a line in the log that says so, and it takes the options of that library:

```sh
fffmpeg -i in.mov -c:v libvpx-vp9 -crf 30 -b:v 0 -row-mt 1 -deadline good -cpu-used 2 -pix_fmt yuv420p -c:a libopus out.webm
fffmpeg -i in.mov -c:v libvpx-vp9 -crf 30 -b:v 0 -pix_fmt yuva420p out.webm      # with transparency
fffmpeg -c:v libvpx-vp9 -i out.webm out.mov                                       # and read back with it, as in ffmpeg
```

* **Quality and rate:** `-crf` (0–63) with `-b:v 0`, `-b:v` alone, both (the bit rate, but not finer than the CRF), `-lossless 1`; CRF 32 if nothing is said, as in ffmpeg.
  `-pass 1` / `-pass 2` with a bit rate: in nine trials of 2 to 6 seconds the second pass was within 2.4 % of the rate wherever the encoder could go that low; one pass missed it by up to 23 %
  on clips that short. The statistics file is the encoder's own, and the first pass takes about as long as `-cpu-used 4`.
* **Time:** `-deadline best | good | realtime`, `-cpu-used` 0 to 5 (higher values are like 5), `-threads`. The stream does not depend on the number of threads. `-row-mt` changes nothing: superblocks are always coded side by side.
* **Structure:** `-g`, `-auto-alt-ref 0` (no hidden pictures), `-lag-in-frames` (up to 25), `-tile-columns`, `-tile-rows`, `-error-resilient`, `-sharpness`, `-force_key_frames`.
* **Formats:** `yuv420p`, `yuva420p`, `yuv420p10le`. Other formats need `-pix_fmt`.
* **Without effect**, with a warning: `-maxrate` / `-minrate` / `-bufsize`, `-qmin` / `-qmax`, `-aq-mode`, `-tune`, `-tune-content`, `-arnr-…`, `-frame-parallel`,
  `-static-thresh`, `-noise-sensitivity` and a few more.
* **Values out of range** end with ffmpeg's exit status (222, and 234 for what is no value), also for the options without effect.

Against libvpx-vp9 in ffmpeg 8.1.2 with the options of the first line above at CRF 20, 30, 40 and 50, both with one thread: five clips of 60 pictures in 1280x720, four from cameras and one of motion graphics, on an
Apple M5. Bits at equal quality (BD-rate; PSNR is that of the three planes as (6Y+U+V)/8, SSIM that of the luma), and processor time:

| Clip | bits, PSNR | bits, SSIM | bits, U / V alone | processor time |
|---|---|---|---|---|
| crowd | −20.6 % | −23.5 % | −23 / −22 % | 0.92× |
| rush hour | −16.7 % | −24.0 % | −20 / −22 % | 1.23× |
| ducks | −35.8 % | −34.5 % | −41 / −37 % | 0.92× |
| four people | −21.7 % | −20.0 % | −25 / −23 % | 0.65× |
| motion graphics | −32.8 % | −37.9 % | −29 / −34 % | 0.76× |
| mean | **−25.5 %** | **−28.0 %** | −27 / −27 % | **0.89×** |

Six clips that the encoder was not tuned on: −20.5 % and −23.2 % on average, the worst −6.7 % and −7.8 %. Drawn graphics gain nothing: a title with turning shapes +2.5 % and −1.7 %,
`testsrc2` +3.7 % and +12.8 %. At `-cpu-used 4`, both encoders: −25.6 % and −28.0 %. That is one pass of libvpx, as the command has it;
against its two passes the mean is −13.4 % and −10.2 %, and the motion graphics clip needs 3 % more bits by SSIM.

With `-auto-alt-ref 0` no picture is coded ahead of its time, and the gain is smaller: −9.1 % and −9.9 % on the five clips, in about the same processor time.

Transparent video (`-pix_fmt yuva420p -auto-alt-ref 0`), with the size of the whole file, colours and transparency; the last column is the quality of the transparency alone, as its own PSNR:

| Clip | bits, PSNR of the colours | bits, PSNR of the transparency |
|---|---|---|
| graphics under a moving soft circle | +2.8 % | −25.9 % |
| a title with turning shapes | −2.0 % | −8.7 % |
| people, cut out by brightness | −10.8 % | +1.7 % |
| traffic under a turning soft wipe | −10.6 % | −30.2 % |
| `testsrc2` under a still ramp | −0.8 % | −35.4 % |
| mean | **−4.3 %** | **−19.7 %** |

Four more that were not tuned on: −4.3 % and −17.7 %, the worst +3.8 %. By SSIM of the colours the circle and `testsrc2` need 6 % more than with libvpx, and one of those four 8 %. Transparency that takes little beside the
colours is coded finer than the CRF says, because it costs next to nothing. It starts anew wherever the colours do, so that a player can enter there; that takes some bytes that libvpx does not spend.

The elapsed time with all ten cores, the whole command at CRF 30 and 1080p against ffmpeg's: 0.76 times for the rush hour, 0.70 for the crowd and for the motion graphics (best of four rounds in turn;
in the median 0.73, 0.58 and 0.67). Other programs took much of the machine meanwhile, so these are rough.

Sixty pictures are little, and no one has
judged the pictures by eye. On x86-64 the encoder has only been compiled, not run; it has no vector code of its own there and will be slower than these numbers.
