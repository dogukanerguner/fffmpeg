#!/bin/bash
# RTP, RTSP output and Icecast output against other implementations.
#
#   scripts/rtp-servers.sh path/to/fffmpeg [ffmpeg] [gstreamer] [mediamtx] [live555] [icecast]
#
# ffmpeg      rtp:// and srtp:// with a session description, RTP/MPEG-TS and RTSP publishing, both ways
# gstreamer   the same with its elements; its RTSP server through an HTTP tunnel and by multicast
# mediamtx    publishing over TCP, UDP and TLS, with passwords; pulling by multicast; it as a player of ours, also
#             by multicast
# live555     an HTTP tunnel
# icecast     a source for it, also encrypted, and what a listener gets
#
# What arrives has to be a piece of the source, without holes, sound and picture in step
# (rtsp-check.py; rtp-reports.py). Needs ffmpeg, python3, docker (mediamtx, live555), icecast2, GStreamer with
# the good, bad, ugly and rtsp plugins. Names and passwords are dummies.
set -u
FF=$(realpath "$1"); shift
PEERS=${*:-ffmpeg gstreamer mediamtx live555 icecast}
HERE=$(dirname "$(realpath "$0")")
W=$(mktemp -d); chmod a+rx "$W"; cd "$W" || exit 2
fail=0
say() { echo "$*"; }
bad() { echo "FAIL: $*"; fail=1; }

# source NAME ENCODERS...
source_file() { ffmpeg -v error -y -f lavfi -i testsrc2=s=1280x720:r=30:d=14 -f lavfi -i "sine=f=440:r=48000:d=14,aeval=val(0)*(0.6+0.4*sin(t*2.7)):c=same" -g 30 "${@:2}" "$1" || exit 2; }
H264="-c:v libx264 -preset veryfast -b:v 4M"
source_file h264-aac.mkv $H264 -bf 0 -c:a aac
source_file h264-opus.mkv $H264 -bf 0 -c:a libopus
source_file bframes-aac.mkv $H264 -bf 2 -c:a aac
source_file h265-opus.mkv -c:v libx265 -preset ultrafast -x265-params log-level=error:bframes=0:repeat-headers=1 -c:a libopus
source_file h264-pcma.mkv $H264 -bf 0 -c:a pcm_alaw -ar 8000

# judge NAME SOURCE SECONDS EXIT LOG [ARGUMENTS OF THE CHECK]; SHOWN=1: only for comparison
judge() {
  local seen c
  seen=$(python3 "$HERE/rtsp-check.py" "$2" got.mkv "$3" "${@:6}" 2>&1); c=$?
  seen=$(echo "$seen" | tail -1)
  if [ -n "${SHOWN:-}" ]; then say "     $1: exit $4: $seen"
  elif [ "$4" = 0 ] && [ "$c" = 0 ]; then say "ok   $1: $seen"
  else grep -i "warning\|rtsp:\|rtp:" "$5" | head -5 | cut -c1-200; bad "$1: exit $4: $seen $(grep -vE 'frame=|^ ' "$5" | tail -4 | cut -c1-200 | tr '\n' '|')"; fi
}
stop() { kill "$1" 2> /dev/null; wait "$1" 2> /dev/null; }
short() { basename "$1" | cut -c1-20; }

# For multicast the receiver is another machine: servers hold on to the port, and send once
# through every interface of their own.
apart() {
  if [ -z "${APART:-}" ]; then
    APART=1
    sudo ip netns add rtpc && sudo ip link add rtph type veth peer name rtpv netns rtpc && sudo ip addr add 10.77.0.1/24 dev rtph &&
      sudo ip link set rtph up && sudo ip netns exec rtpc ip link set lo up && sudo ip netns exec rtpc ip addr add 10.77.0.2/24 dev rtpv &&
      sudo ip netns exec rtpc ip link set rtpv up && sudo ip netns exec rtpc ip route add default via 10.77.0.1 &&
      sudo ip route add 239.0.0.0/8 dev rtph || bad "no second network"
  fi
  sudo ip netns exec rtpc "$@"
}

port=21000
KEY=AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwd; KEYHEX=000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d
# session NAME SENDER RECEIVER SOURCE: two rtp:// outputs, and the description of both. LATE=1:
# the receiver comes when the sender is running already. AT: another address; WITH: options for the sound;
# SUITE: encrypted, with a dummy key.
session() {
  local s r u; port=$((port + 10)); rm -f s.sdp got.mkv
  local k=; u="rtp://${AT:-127.0.0.1}"; [ -n "${SUITE:-}" ] && k="-srtp_out_suite $SUITE -srtp_out_params $KEY" && u="s$u"
  local out=(-map 0:v -c copy $k -f rtp "$u:$port" -map 0:a -c copy ${WITH:-} $k -f rtp "$u:$((port + 4))" -sdp_file s.sdp)
  [ -z "${LATE:-}" ] && "$2" -v error -nostdin -y -t 0.1 -i "$4" "${out[@]}" > /dev/null 2>&1
  timeout -k 5 60 "$3" -v error -nostdin -y -protocol_whitelist file,udp,rtp,srtp -i "$([ -n "${LATE:-}" ] && while [ ! -s s.sdp ]; do sleep 0.1; done; echo s.sdp)" -t 5 -map 0 -c copy ${GET:-} got.mkv > rx.log 2>&1 & r=$!
  [ -z "${LATE:-}" ] && sleep 1.5
  "$2" -v error -nostdin -re -i "$4" "${out[@]}" > tx.log 2>&1 & s=$!
  wait $r; r=$?
  stop $s
  [ "$3" = ffmpeg ] && set -- "$@" hole
  judge "$1" "$4" 5 $r rx.log "${@:5}"
}

# publish NAME SENDER RECEIVER SOURCE TRANSPORT: to an input that listens. LOGIN: the name and password it asks for
publish() {
  local r url; port=$((port + 10)); rm -f got.mkv; url="rtsp://${LOGIN:+$LOGIN@}${AT:-127.0.0.1}:$port/live"
  timeout -k 5 40 "$3" -v error -nostdin -y -listen_timeout 20 -rtsp_flags listen -i "$url" -t 5 -map 0 -c copy ${GET:-} got.mkv > rx.log 2>&1 & r=$!
  sleep 2
  [ -n "${LOGIN:-}" ] && { timeout 20 "$2" -v error -nostdin -re -i "$4" -map 0 -c copy -rtsp_transport "$5" -f rtsp "${url/:dummy/:wrong}" > no.log 2>&1 && bad "$1: a wrong password will do"; }
  timeout -k 5 40 "$2" -v error -nostdin -re -i "$4" -map 0 -c copy ${WITH:-} -rtsp_transport "$5" -f rtsp "$url" > tx.log 2>&1
  wait $r; r=$?
  judge "$1" "$4" 5 $r rx.log $([ "$3" = ffmpeg ] && echo hole)
}

# serve NAME SOURCE PLAYERS...: our output listens and all players come at once, or 1 s after each other (LATE=1).
# A player is a command that writes to OUT, from URL, for about 5 s. (Without the burst that -re begins with, as a
# live source: GStreamer over UDP and MediaMTX go by when packets arrive.)
serve() {
  local s i r name="$1" src="$2" logs=() pids=(); port=$((port + 10)); shift 2
  "$FF" -v error -nostdin -re -readrate_initial_burst 0 -i "$src" -map 0 -c copy ${WITH:-} -rtsp_flags listen -listen_timeout 20 -f rtsp "rtsp://${LOGIN:+$LOGIN@}${AT:-127.0.0.1}:$port/live" > tx.log 2>&1 & s=$!
  sleep 1; i=0
  for x in "$@"; do
    i=$((i + 1)); rm -f "got$i.mkv"
    OUT="got$i.mkv" URL="rtsp://${LOGIN:+$LOGIN@}${AT:-127.0.0.1}:$port/live" bash -c "$x" > "rx$i.log" 2>&1 & pids+=($!)
    [ -n "${LATE:-}" ] && sleep 1.3
  done
  i=0
  for x in "$@"; do
    i=$((i + 1)); wait "${pids[$((i - 1))]}"; r=$?; [[ $x = *INT* && $r = 124 ]] && r=0; # (GStreamer is told to stop)
     mv "got$i.mkv" got.mkv 2> /dev/null
    judge "$name, player $i ($(echo "$x" | grep -oE 'gst-launch|fffmpeg|ffmpeg' | head -1))" "$src" 4 $r "rx$i.log" hole ${CHECK:-}
  done
  wait $s; r=$?; [ $r = 0 ] || bad "$name: the server ends with $r: $(tail -3 tx.log)"
}
plays() { echo "timeout -k 5 40 $1 -v error -nostdin -y -rtsp_transport $2 -i \$URL -t 5 -map 0 -c copy ${GET:-} \$OUT"; }

# transport stream NAME SENDER RECEIVER
stream() {
  local s r; port=$((port + 10)); rm -f got.mkv
  "$2" -v error -nostdin -re -i h264-aac.mkv -map 0 -c copy -f rtp_mpegts "rtp://$4:$port?ttl=1" > tx.log 2>&1 & s=$!
  sleep 1
  timeout -k 5 40 "$3" -v error -nostdin -y -i "rtp://$4:$port" -t 5 -map 0 -c copy got.mkv > rx.log 2>&1; r=$?
  stop $s
  judge "$1" h264-aac.mkv 5 $r rx.log
}

for s in $PEERS; do
  say "== $s"
  case $s in
  ffmpeg)
    for f in h264-aac bframes-aac h265-opus; do
      python3 "$HERE/rtp-reports.py" "$FF" $f.mkv || fail=1
      python3 "$HERE/rtp-reports.py" ffmpeg $f.mkv shown
    done
    for f in h264-aac h264-opus bframes-aac h265-opus h264-pcma; do
      # (it cannot write pictures without a dts to a file: B pictures go to GStreamer below)
      [ $f = bframes-aac ] || session "rtp, $f, ours to ffmpeg" "$FF" ffmpeg $f.mkv
      # (ffmpeg gives its two outputs clocks of their own: the check is what it makes of them itself)
      SHOWN=1 session "rtp, $f, ffmpeg to ffmpeg" ffmpeg ffmpeg $f.mkv
      session "rtp, $f, ffmpeg to ours" ffmpeg "$FF" $f.mkv anysync
      session "rtp, $f, ours to ours" "$FF" "$FF" $f.mkv
      LATE=1 session "rtp, $f, ours to ours, late" "$FF" "$FF" $f.mkv
    done
    stream "rtp_mpegts, ours to ffmpeg" "$FF" ffmpeg 127.0.0.1
    SHOWN=1 stream "rtp_mpegts, ffmpeg to ffmpeg" ffmpeg ffmpeg 127.0.0.1
    stream "rtp_mpegts, ffmpeg to ours" ffmpeg "$FF" 127.0.0.1
    for t in tcp udp; do
      for f in h264-aac h264-opus h265-opus h264-pcma; do
        publish "rtsp, $f, $t, ours to ffmpeg" "$FF" ffmpeg $f.mkv $t
        [ $f = h264-aac ] && SHOWN=1 publish "rtsp, $f, $t, ffmpeg to ffmpeg" ffmpeg ffmpeg $f.mkv $t
        publish "rtsp, $f, $t, ffmpeg to ours" ffmpeg "$FF" $f.mkv $t
      done
      publish "rtsp, bframes-aac, $t, ours to ours" "$FF" "$FF" bframes-aac.mkv $t
      LOGIN=camera:dummypassword publish "rtsp, a password, $t, ffmpeg to ours" ffmpeg "$FF" h264-aac.mkv $t
      LOGIN=camera:dummypassword publish "rtsp, a password, $t, ours to ours" "$FF" "$FF" h264-aac.mkv $t
    done
    for x in AES_CM_128_HMAC_SHA1_80 AES_CM_128_HMAC_SHA1_32; do
      SUITE=$x session "srtp, $x, ours to ffmpeg" "$FF" ffmpeg h264-opus.mkv
      SUITE=$x SHOWN=1 session "srtp, $x, ffmpeg to ffmpeg" ffmpeg ffmpeg h264-opus.mkv
      SUITE=$x session "srtp, $x, ffmpeg to ours" ffmpeg "$FF" h264-opus.mkv anysync
      SUITE=$x LATE=1 session "srtp, $x, ours to ours, late" "$FF" "$FF" bframes-aac.mkv
    done
    # by multicast, all of them the same packets
    apart true; IN="sudo ip netns exec rtpc"
    AT=10.77.0.1 WITH="-rtsp_transport udp_multicast+tcp" serve "serving by multicast" h264-opus.mkv "$IN $(plays ffmpeg udp_multicast)" "$IN $(plays "$FF" udp_multicast)" "$IN $(plays ffmpeg tcp)"
    AT=10.77.0.1 LATE=1 WITH="-rtsp_transport udp_multicast -multicast_address 239.9.9.9 -ttl 2" serve "serving by multicast, one after the other" h264-aac.mkv "$IN $(plays ffmpeg udp_multicast)" "$IN $(plays "$FF" udp_multicast)"
    # AAC in its other packets (ffmpeg does not mark the ones it gets as keys, and copies none without -copyinkf)
    GET="-copyinkf:a"
    WITH="-rtpflags latm" session "rtp, LATM, ours to ffmpeg" "$FF" ffmpeg h264-aac.mkv
    GET= WITH="-rtpflags latm" session "rtp, LATM, ffmpeg to ours" ffmpeg "$FF" h264-aac.mkv anysync
    WITH="-rtpflags latm" publish "rtsp, LATM, tcp, ours to ffmpeg" "$FF" ffmpeg h264-aac.mkv tcp
    GET= WITH="-rtpflags latm" publish "rtsp, LATM, tcp, ffmpeg to ours" ffmpeg "$FF" h264-aac.mkv tcp
    WITH="-rtpflags latm" serve "serving LATM" h264-aac.mkv "$(plays ffmpeg tcp)"
    GET=
    # players
    for f in h264-aac h265-opus; do
      serve "serving $f" $f.mkv "$(plays ffmpeg tcp)" "$(plays ffmpeg udp)" "$(plays "$FF" tcp)" "$(plays "$FF" udp)"
      LATE=1 serve "serving $f, one after the other" $f.mkv "$(plays ffmpeg tcp)" "$(plays ffmpeg udp)" "$(plays "$FF" tcp)" "$(plays "$FF" udp)"
    done
    LOGIN=camera:dummypassword serve "serving with a password" h264-opus.mkv "$(plays ffmpeg tcp)" "$(plays "$FF" udp)"
    # IPv6
    if ping -c 1 ::1 > /dev/null 2>&1; then
      AT="[::1]" session "IPv6, rtp, ours to ffmpeg" "$FF" ffmpeg h264-opus.mkv
      AT="[::1]" session "IPv6, rtp, ffmpeg to ours" ffmpeg "$FF" h264-opus.mkv anysync
      for t in tcp udp; do
        AT="[::1]" publish "IPv6, rtsp, $t, ours to ffmpeg" "$FF" ffmpeg h264-opus.mkv $t
        AT="[::1]" SHOWN=1 publish "IPv6, rtsp, $t, ffmpeg to ffmpeg" ffmpeg ffmpeg h264-opus.mkv $t
        AT="[::1]" publish "IPv6, rtsp, $t, ffmpeg to ours" ffmpeg "$FF" h264-opus.mkv $t
        AT="[::1]" serve "IPv6, serving, $t" h264-opus.mkv "$(plays ffmpeg $t)" "$(plays "$FF" $t)"
      done
      AT="[ff15::4242]" session "IPv6 multicast, rtp, ours to ours" "$FF" "$FF" h264-opus.mkv
    else say "ok   (no IPv6 here)"; fi ;;
  gstreamer)
    for x in "h264-aac rtph264depay!h264parse rtpmp4gdepay!aacparse" "bframes-aac rtph264depay!h264parse!h264timestamper rtpmp4gdepay!aacparse" "h264-opus rtph264depay!h264parse rtpopusdepay!opusparse" \
      "h265-opus rtph265depay!h265parse rtpopusdepay!opusparse" "h264-pcma rtph264depay!h264parse rtppcmadepay"; do
      for tx in "$FF" ffmpeg; do
        set -- $x; port=$((port + 10)); rm -f s.sdp got.mkv
        "$tx" -v error -nostdin -re -i "$1.mkv" -map 0:v -c copy -f rtp "rtp://127.0.0.1:$port" -map 0:a -c copy -f rtp "rtp://127.0.0.1:$((port + 4))" -sdp_file s.sdp > tx.log 2>&1 & p=$!
        for _ in $(seq 100); do [ -s s.sdp ] && break; sleep 0.1; done
        timeout -s INT -k 5 8 gst-launch-1.0 -e filesrc location=s.sdp ! sdpdemux name=d latency=200 \
          d.stream_0 ! queue ! ${2//!/ ! } ! matroskamux name=m ! filesink location=got.mkv d.stream_1 ! queue ! ${3//!/ ! } ! m. > rx.log 2>&1
        stop $p
        # (B pictures: it goes by when packets arrive, and ours leave so that this fits)
        set -- "$1" $([ "$1" = bframes-aac ] && echo hole)
        if [ "$tx" = ffmpeg ]; then SHOWN=1 judge "the same by ffmpeg" "$1.mkv" 5 0 rx.log
        else judge "rtp, $1, ours to gstreamer" "$1.mkv" 5 0 rx.log "${@:2}"; fi
      done
    done
    for x in "h264-aac h264parse!rtph264pay mpeg4 aacparse!rtpmp4gpay" "h264-opus h264parse!rtph264pay opus opusparse!rtpopuspay" "h265-opus h265parse!rtph265pay opus opusparse!rtpopuspay"; do
      set -- $x; port=$((port + 10)); rm -f got.mkv
      n=H264; [ "$1" = h265-opus ] && n=H265
      printf 'v=0\no=- 0 0 IN IP4 127.0.0.1\ns=G\nc=IN IP4 127.0.0.1\nt=0 0\nm=video %d RTP/AVP 96\na=rtpmap:96 %s/90000\nm=audio %d RTP/AVP 97\n' $port $n $((port + 2)) > s.sdp
      if [ "$3" = opus ]; then printf 'a=rtpmap:97 OPUS/48000/2\na=fmtp:97 sprop-stereo=0\n' >> s.sdp
      else printf 'a=rtpmap:97 MPEG4-GENERIC/48000/1\na=fmtp:97 streamtype=5;profile-level-id=2;mode=AAC-hbr;config=%s;sizelength=13;indexlength=3;indexdeltalength=3\n' \
        "$(ffprobe -v error -select_streams a -show_entries stream=extradata -show_data "$1.mkv" | sed -n 's/^00000000: \([0-9a-f ]*\)  .*/\1/p' | tr -d ' ')" >> s.sdp; fi
      timeout -k 5 40 "$FF" -v error -nostdin -y -i s.sdp -t 5 -map 0 -c copy got.mkv > rx.log 2>&1 & r=$!
      sleep 1
      gst-launch-1.0 rtpbin name=b filesrc location="$1.mkv" ! matroskademux name=d \
        d. ! queue ! ${2//!/ ! } config-interval=-1 pt=96 ! b.send_rtp_sink_0 b.send_rtp_src_0 ! udpsink host=127.0.0.1 port=$port \
        b.send_rtcp_src_0 ! udpsink host=127.0.0.1 port=$((port + 1)) sync=false async=false \
        d. ! queue ! ${4//!/ ! } pt=97 ! b.send_rtp_sink_1 b.send_rtp_src_1 ! udpsink host=127.0.0.1 port=$((port + 2)) \
        b.send_rtcp_src_1 ! udpsink host=127.0.0.1 port=$((port + 3)) sync=false async=false > tx.log 2>&1 & p=$!
      wait $r; r=$?
      stop $p
      judge "rtp, $1, gstreamer to ours" "$1.mkv" 5 $r rx.log
    done
    # SRTP by its elements, which know no descriptions: ours to it, and it to ours
    for a in 80 32; do
      suite=AES_CM_128_HMAC_SHA1_$a; port=$((port + 10)); rm -f got.mkv
      caps() { echo "application/x-srtp,media=$1,clock-rate=$2,encoding-name=$3,payload=$4,ssrc=(uint)$5,srtp-key=(buffer)$KEYHEX,srtp-cipher=aes-128-icm,srtp-auth=hmac-sha1-$a,srtcp-cipher=aes-128-icm,srtcp-auth=hmac-sha1-80"; }
      timeout -s INT -k 5 9 gst-launch-1.0 -e udpsrc port=$port caps="$(caps video 90000 H264 96 77)" ! srtpdec ! rtph264depay ! h264parse ! queue ! matroskamux name=m ! filesink location=got.mkv \
        udpsrc port=$((port + 4)) caps="$(caps audio 48000 OPUS 97 78)" ! srtpdec ! rtpopusdepay ! opusparse ! queue ! m. > rx.log 2>&1 & r=$!
      sleep 1; k="-srtp_out_suite $suite -srtp_out_params $KEY"
      timeout 30 "$FF" -v error -nostdin -re -i h264-opus.mkv -t 7 -map 0:v -c copy -ssrc 77 $k -f rtp "srtp://127.0.0.1:$port" -t 7 -map 0:a -c copy -ssrc 78 $k -f rtp "srtp://127.0.0.1:$((port + 4))" -sdp_file s.sdp > tx.log 2>&1
      wait $r
      # (without the reports: it takes the times of arrival)
      judge "srtp, $suite, ours to gstreamer" h264-opus.mkv 4 0 rx.log anysync times
      port=$((port + 10)); rm -f got.mkv
      printf 'v=0\no=- 0 0 IN IP4 127.0.0.1\ns=G\nc=IN IP4 127.0.0.1\nt=0 0\nm=video %d RTP/SAVP 96\na=rtpmap:96 H264/90000\na=crypto:1 %s inline:%s\nm=audio %d RTP/SAVP 97\na=rtpmap:97 OPUS/48000/2\na=fmtp:97 sprop-stereo=0\na=crypto:1 %s inline:%s|2^31\n' \
        $port $suite $KEY $((port + 2)) $suite $KEY > s.sdp
      timeout -k 5 40 "$FF" -v error -nostdin -y -i s.sdp -t 5 -map 0 -c copy got.mkv > rx.log 2>&1 & r=$!
      sleep 1
      e="srtpenc key=$KEYHEX rtp-cipher=aes-128-icm rtp-auth=hmac-sha1-$a rtcp-cipher=aes-128-icm rtcp-auth=hmac-sha1-80"
      gst-launch-1.0 rtpbin name=b filesrc location=h264-opus.mkv ! matroskademux name=d \
        d. ! queue ! h264parse ! rtph264pay config-interval=-1 pt=96 ! b.send_rtp_sink_0 b.send_rtp_src_0 ! $e name=e0 e0.rtp_src_0 ! udpsink host=127.0.0.1 port=$port \
        b.send_rtcp_src_0 ! e0.rtcp_sink_0 e0.rtcp_src_0 ! udpsink host=127.0.0.1 port=$((port + 1)) sync=false async=false \
        d. ! queue ! opusparse ! rtpopuspay pt=97 ! b.send_rtp_sink_1 b.send_rtp_src_1 ! $e name=e1 e1.rtp_src_0 ! udpsink host=127.0.0.1 port=$((port + 2)) \
        b.send_rtcp_src_1 ! e1.rtcp_sink_0 e1.rtcp_src_0 ! udpsink host=127.0.0.1 port=$((port + 3)) sync=false async=false > tx.log 2>&1 & p=$!
      wait $r; r=$?
      stop $p; [ $r = 0 ] || tail -3 tx.log
      judge "srtp, $suite, gstreamer to ours" h264-opus.mkv 5 $r rx.log
    done
    for t in tcp udp; do
      port=$((port + 10)); rm -f got.mkv
      timeout -k 5 40 "$FF" -v error -nostdin -y -listen_timeout 20 -i "rtsp://127.0.0.1:$port/live" -t 5 -map 0 -c copy got.mkv > rx.log 2>&1 & r=$!
      sleep 1
      gst-launch-1.0 rtspclientsink name=s protocols=$t location="rtsp://127.0.0.1:$port/live" filesrc location=h264-opus.mkv ! matroskademux name=d \
        d. ! queue ! h264parse ! s. d. ! queue ! opusparse ! s. > tx.log 2>&1 & p=$!
      wait $r; r=$?
      stop $p
      [ $r = 0 ] || tail -3 tx.log
      judge "rtsp, h264-opus, $t, rtspclientsink to ours" h264-opus.mkv 5 $r rx.log
    done
    # as a player of ours
    gst() { echo "timeout -s INT -k 5 9 gst-launch-1.0 -e rtspsrc location=\$URL protocols=$1 latency=300 name=s s. ! ${2//!/ ! } ! queue ! matroskamux name=m ! filesink location=\$OUT s. ! ${3//!/ ! } ! queue ! m."; }
    for t in tcp udp; do
      LOGIN=camera:dummypassword serve "serving h264-opus, $t" h264-opus.mkv "$(gst $t rtph264depay!h264parse rtpopusdepay!opusparse)" "$(plays ffmpeg $t)"
      serve "serving h264-aac, $t" h264-aac.mkv "$(gst $t rtph264depay!h264parse rtpmp4gdepay!aacparse)"
      # (over UDP it gives pictures times by when they arrive)
      CHECK="anysync times" serve "serving bframes-aac, $t (sound: anysync)" bframes-aac.mkv "$(gst $t rtph264depay!h264parse!h264timestamper rtpmp4gdepay!aacparse)"
    done
    apart true
    AT=10.77.0.1 WITH="-rtsp_transport udp_multicast" serve "serving h264-opus by multicast" h264-opus.mkv "sudo ip netns exec rtpc $(gst udp-mcast rtph264depay!h264parse rtpopusdepay!opusparse)" "sudo ip netns exec rtpc $(plays "$FF" udp_multicast)"
    WITH="-rtpflags latm" serve "serving h264-aac as LATM" h264-aac.mkv "$(gst tcp rtph264depay!h264parse rtpmp4adepay!aacparse)"
    cat > gst.py <<P
import gi
gi.require_version("Gst", "1.0"); gi.require_version("GstRtspServer", "1.0"); gi.require_version("GstRtsp", "1.0")
from gi.repository import Gst, GstRtspServer, GstRtsp, GLib
Gst.init(None)
server = GstRtspServer.RTSPServer(); server.set_service("18610")
def mount(path, multicast, file="h264-opus.mkv", sound="opusparse ! rtpopuspay"):
    f = GstRtspServer.RTSPMediaFactory()
    f.set_launch("( filesrc location=$W/" + file + " ! matroskademux name=d d. ! queue ! h264parse ! rtph264pay pt=96 name=pay0 d. ! queue ! " + sound + " pt=97 name=pay1 )")
    if multicast:
        pool = GstRtspServer.RTSPAddressPool()
        pool.add_range("239.8.8.1", "239.8.8.9", 26000, 26100, 1)
        f.set_address_pool(pool); f.set_protocols(GstRtsp.RTSPLowerTrans.UDP_MCAST)
    server.get_mount_points().add_factory(path, f)
mount("/any", False); mount("/group", True); mount("/latm", False, "h264-aac.mkv", "aacparse ! rtpmp4apay")
server.attach(None); print("READY", flush=True); GLib.MainLoop().run()
P
    python3 gst.py > gstreamer.log 2>&1 & g=$!
    sleep 4
    for x in "http any h264-opus" "udp_multicast group h264-opus" "tcp latm h264-aac"; do
      set -- $x; rm -f got.mkv; go=; [ "$1" = udp_multicast ] && go=apart && apart true
      host=127.0.0.1; [ -n "$go" ] && host=10.77.0.1
      $go timeout -k 5 40 "$FF" -v verbose -nostdin -y -rtsp_transport "$1" -i "rtsp://$host:18610/$2" -t 5 -map 0 -c copy got.mkv > rx.log 2>&1
      judge "gstreamer's server, $1, $2" $3.mkv 5 $? rx.log
      rm -f got.mkv
      $go timeout -k 5 40 ffmpeg -v error -nostdin -y -rtsp_transport "$1" -i "rtsp://$host:18610/$2" -t 5 -map 0 -c copy got.mkv > rx.log 2>&1
      SHOWN=1 judge "gstreamer's server, $1, $2, ffmpeg" $3.mkv 5 $? rx.log
    done
    stop $g ;;
  mediamtx)
    openssl req -x509 -newkey rsa:2048 -nodes -keyout ca.key -out ca.crt -days 2 -subj "/CN=test CA" 2> /dev/null
    openssl req -newkey rsa:2048 -nodes -keyout server.key -out server.csr -subj /CN=localhost 2> /dev/null
    printf 'subjectAltName=DNS:localhost,IP:127.0.0.1\nbasicConstraints=CA:FALSE\n' > ext
    openssl x509 -req -in server.csr -CA ca.crt -CAkey ca.key -CAcreateserial -days 2 -extfile ext -out server.crt 2> /dev/null
    chmod a+r server.key
    cat > mtx.yml <<Y
rtspEncryption: "optional"
rtspServerKey: /cfg/server.key
rtspServerCert: /cfg/server.crt
rtspTransports: [udp, multicast, tcp]
rtspAuthMethods: [digest]
rtmp: no
hls: no
webrtc: no
srt: no
authInternalUsers:
- user: any
  permissions:
  - action: publish
    path: ~^live/
  - action: read
- user: camera
  pass: dummypassword
  permissions:
  - action: publish
    path: closed
paths:
  pulled:
    source: rtsp://camera:dummypassword@127.0.0.1:18554/live
    rtspTransport: tcp
    sourceOnDemand: yes
  pulledudp:
    source: rtsp://camera:dummypassword@127.0.0.1:18555/live
    rtspTransport: udp
    sourceOnDemand: yes
  pulledgroup:
    source: rtsp://camera:dummypassword@10.77.0.1:18556/live
    rtspTransport: multicast
    sourceOnDemand: yes
  ~^live/absolute:
    useAbsoluteTimestamp: yes
  all_others:
Y
    docker run -d --name rtp-mediamtx --network host -v "$W:/cfg:ro" bluenviron/mediamtx:latest /cfg/mtx.yml > /dev/null || { bad "$s does not start"; continue; }
    sleep 4; u=rtsp://127.0.0.1:8554
    # to NAME SENDER SOURCE URL PATH [OPTIONS OF THE SENDER...]; PULL="PROGRAM OPTIONS"
    to() {
      local s r; rm -f got.mkv
      "$2" -v error -nostdin -re -i "$3" -map 0 -c copy "${@:6}" -f rtsp "$4/$5" > tx.log 2>&1 & s=$!
      sleep 2.5
      ${GO:-} timeout -k 5 40 ${PULL:-ffmpeg -rtsp_transport tcp} -v error -nostdin -y -i "${FROM:-$u}/$5" -t 5 -map 0 -c copy got.mkv > rx.log 2>&1; r=$?
      stop $s
      [ $r = 0 ] || tail -3 tx.log
      judge "$1" "$3" 5 $r rx.log hole ${CHECK:-}
    }
    # (B pictures: the server goes by when packets arrive, and we send them so that this fits)
    PULL="$FF -rtsp_transport tcp" to "publishing to mediamtx, bframes-aac, tcp, pulled by us" "$FF" bframes-aac.mkv $u live/b
    SHOWN=1 PULL="$FF -rtsp_transport tcp" to "the same published by ffmpeg" ffmpeg bframes-aac.mkv $u live/bf
    # (here it takes the times of our reports)
    PULL="$FF -rtsp_transport tcp" to "the same with useAbsoluteTimestamp" "$FF" bframes-aac.mkv $u live/absolute
    PULL="$FF -rtsp_transport tcp" to "publishing to mediamtx, LATM" "$FF" h264-aac.mkv $u live/latm -rtpflags latm
    to "publishing to mediamtx, IPv6, tcp" "$FF" h264-opus.mkv "rtsp://[::1]:8554" live/six -rtsp_transport tcp
    to "publishing to mediamtx, IPv6, udp" "$FF" h264-opus.mkv "rtsp://[::1]:8554" live/sixu -rtsp_transport udp
    # it as a player of ours
    apart true
    for x in "tcp 18554 pulled 127.0.0.1 udp+tcp" "udp 18555 pulledudp 127.0.0.1 udp+tcp" "multicast 18556 pulledgroup 10.77.0.1 udp_multicast"; do
      set -- $x; rm -f got.mkv
      "$FF" -v error -nostdin -re -readrate_initial_burst 0 -stream_loop 2 -i h264-opus.mkv -t 25 -map 0 -c copy -rtsp_flags listen -rtsp_transport "$5" -listen_timeout 30 -f rtsp "rtsp://camera:dummypassword@$4:$2/live" > tx.log 2>&1 & p=$!
      sleep 2
      timeout -k 5 40 ffmpeg -v error -nostdin -y -rtsp_transport tcp -i "$u/$3" -t 4 -map 0 -c copy got.mkv > rx.log 2>&1; r=$?
      judge "mediamtx pulls from us, $1" h264-opus.mkv 4 $r rx.log anysync times
      wait $p || bad "our server: $(tail -2 tx.log)"
    done
    for f in h264-aac h264-opus h265-opus h264-pcma; do
      for t in tcp udp; do
        to "publishing to mediamtx, $f, $t" "$FF" $f.mkv $u live/$f-$t -rtsp_transport $t
        SHOWN=1 to "the same by ffmpeg" ffmpeg $f.mkv $u live/$f-$t-f -rtsp_transport $t
      done
    done
    f=h264-opus
    to "publishing to mediamtx, no transport given" "$FF" $f.mkv $u live/any
    to "publishing to mediamtx with a password" "$FF" $f.mkv "rtsp://camera:dummypassword@127.0.0.1:8554" closed -v verbose
    grep -o "authentication: .*" tx.log | sort -u
    # (the same stream for a puller that does not guess times)
    PULL="$FF -rtsp_transport tcp" to "the same pulled by us" "$FF" $f.mkv "rtsp://camera:dummypassword@127.0.0.1:8554" closed
    to "publishing to mediamtx, rtsps" "$FF" $f.mkv "rtsps://localhost:8322" live/tls -ca_file ca.crt
    apart true; FROM=rtsp://10.77.0.1:8554; GO=apart
    PULL="$FF -rtsp_transport udp_multicast" to "pulling from mediamtx by multicast" "$FF" $f.mkv $u live/group
    PULL="ffmpeg -rtsp_transport udp_multicast" SHOWN=1 to "the same by ffmpeg" "$FF" $f.mkv $u live/group2
    FROM=; GO=
    refused() { # NAME URL
      timeout -k 5 30 "$FF" -v error -nostdin -re -i $f.mkv -t 3 -c copy -f rtsp "$2" > no.log 2>&1; local r=$?
      if [ $r != 0 ] && [ $r != 124 ] && ! grep -q wrongpassword no.log; then say "ok   mediamtx: $1: exit $r: $(head -1 no.log | cut -c1-200)"; else bad "$1: exit $r $(tail -2 no.log)"; fi
    }
    refused "wrong password" "rtsp://camera:wrongpassword@127.0.0.1:8554/closed"
    refused "no password" "$u/closed"
    refused "unknown certificate" "rtsps://127.0.0.1:8322/live/none"
    # longer than a session lives without a word from us
    "$FF" -v error -nostdin -re -stream_loop -1 -i $f.mkv -t 80 -map 0 -c copy -rtsp_transport udp -f rtsp "$u/live/long" > tx.log 2>&1 & p=$!
    sleep 70; n=$(timeout 30 ffprobe -v error -rtsp_transport tcp -read_intervals %+3 -count_packets -select_streams v -show_entries stream=nb_read_packets -of csv=p=0 "$u/live/long" | tr -dc 0-9)
    wait $p; r=$?
    [ $r = 0 ] && [ "${n:-0}" -gt 40 ] && say "ok   mediamtx: 80 seconds over UDP" || bad "80 seconds: exit $r, $n pictures $(tail -2 tx.log)"
    # the server goes away and comes back
    "$FF" -v warning -nostdin -re -stream_loop -1 -i $f.mkv -t 32 -map 0 -c copy -rtsp_transport tcp -reconnect 1 -reconnect_delay_max 2 -f rtsp "$u/live/again" > tx.log 2>&1 & p=$!
    sleep 5; docker restart -t 1 rtp-mediamtx > /dev/null; sleep 9; rm -f got.mkv
    timeout -k 5 40 ffmpeg -v error -nostdin -y -rtsp_transport tcp -i "$u/live/again" -t 4 -map 0 -c copy got.mkv > rx.log 2>&1; r=$?
    wait $p; q=$?
    n=$(ffprobe -v error -count_packets -select_streams v -show_entries stream=nb_read_packets -of csv=p=0 got.mkv | tr -dc 0-9)
    [ $r$q = 00 ] && [ "${n:-0}" -gt 80 ] && say "ok   mediamtx: started again while we publish with -reconnect 1: $n pictures after it" || bad "restart: exits $r $q, $n pictures: $(tail -4 tx.log)"
    docker logs rtp-mediamtx > $s.log 2>&1; docker rm -f rtp-mediamtx > /dev/null
    grep ERR $s.log && bad "mediamtx logged errors" ;;
  live555)
    # its example server, which plays test.mkv; from Alpine, the others have no package of it
    mkdir -p files; cp h264-opus.mkv files/test.mkv
    docker run -d --name rtp-live555 --network host -v "$W/files:/files:ro" -w /files alpine:latest \
      sh -c "apk add -q live-media-utils && exec testOnDemandRTSPServer" > /dev/null
    for _ in $(seq 40); do docker logs rtp-live555 > live555.log 2>&1; grep -q "RTSP-over-HTTP\|matroska" live555.log && sleep 2 && break; sleep 1; done
    docker logs rtp-live555 > live555.log 2>&1
    p=$(grep -oE 'port [0-9]+ for optional RTSP-over-HTTP' live555.log | grep -oE '[0-9]+')
    u=$(grep -oE 'rtsp://[^" ]*matroska[^" ]*' live555.log | head -1)
    if [ -n "$u" ] && [ -n "$p" ]; then
      u=$(echo "$u" | sed -E "s#^rtsp://([^:/]*)(:[0-9]+)?/#rtsp://\1:$p/#")
      rm -f got.mkv
      timeout -k 5 40 "$FF" -v error -nostdin -y -rtsp_transport http -i "$u" -t 5 -map 0 -c copy got.mkv > rx.log 2>&1
      judge "live555 through HTTP, port $p" h264-opus.mkv 5 $? rx.log
      rm -f got.mkv
      timeout -k 5 40 ffmpeg -v error -nostdin -y -rtsp_transport http -i "$u" -t 5 -map 0 -c copy got.mkv > rx.log 2>&1
      SHOWN=1 judge "the same by ffmpeg" h264-opus.mkv 5 $? rx.log
    else
      say "ok   (skipped: live555 offers no tunnel: $(tail -2 live555.log | tr '\n' ' '))"
    fi
    docker rm -f rtp-live555 > /dev/null ;;
  icecast)
    mkdir -p ice; chmod a+rwx ice
    cat > ice.xml <<X
<icecast><limits><clients>20</clients><sources>5</sources></limits>
<authentication><source-password>dummypassword</source-password><admin-user>admin</admin-user><admin-password>dummyadmin</admin-password></authentication>
<hostname>localhost</hostname><listen-socket><port>18700</port></listen-socket>
<paths><basedir>/usr/share/icecast2</basedir><logdir>$W/ice</logdir><webroot>/usr/share/icecast2/web</webroot><adminroot>/usr/share/icecast2/admin</adminroot></paths>
<logging><accesslog>access.log</accesslog><errorlog>error.log</errorlog><loglevel>3</loglevel></logging></icecast>
X
    icecast2 -c ice.xml > icecast.log 2>&1 & i=$!
    sleep 2; ffmpeg -v error -y -f lavfi -i "sine=f=440:r=48000:d=30" -c:a flac tone.flac
    for x in "mp3 libmp3lame mp3 audio/mpeg" "ogg libopus ogg application/ogg" "aac aac adts audio/aac"; do
      set -- $x
      enc="-c:a $2 -b:a 96k"
      "$FF" -v error -nostdin -re -i tone.flac $enc -ice_name "Dummy radio" -f "$3" "icecast://source:dummypassword@127.0.0.1:18700/live.$1" > tx.log 2>&1 & p=$!
      sleep 4
      curl -s -m 3 -D head.txt -o /dev/null "http://127.0.0.1:18700/live.$1"
      type=$(tr -d '\r' < head.txt | sed -n 's/^[Cc]ontent-[Tt]ype: //p'); name=$(tr -d '\r' < head.txt | sed -n 's/^icy-name: *//Ip')
      ffmpeg -v error -nostdin -y -i "http://127.0.0.1:18700/live.$1" -t 4 -c copy got.mka > rx.log 2>&1; r=$?
      ours=$("$FF" -v error -nostdin -y -i "http://127.0.0.1:18700/live.$1" -t 3 -f null - 2>&1; echo "exit $?")
      stop $p
      d=$(ffprobe -v error -show_entries format=duration -of csv=p=0 got.mka | cut -d. -f1)
      if [ $r = 0 ] && [ "${d:-0}" -ge 3 ] && [ "$type" = "$4" ] && [ "$name" = "Dummy radio" ] && [ "$ours" = "exit 0" ]; then say "ok   icecast, $1: $type, '$name', ${d} s heard by ffmpeg, and by us"
      else bad "icecast, $1: exit $r, $type, '$name', $d s, ours: $ours; $(tail -2 tx.log) $(tail -2 rx.log)"; fi
    done
    "$FF" -v error -nostdin -re -i tone.flac -t 5 -c:a libmp3lame -legacy_icecast 1 -f mp3 "icecast://source:dummypassword@127.0.0.1:18700/old.mp3" > tx.log 2>&1
    r=$?; grep -q "/old.mp3" ice/error.log && [ $r = 0 ] && say "ok   icecast, the method SOURCE" || bad "icecast, SOURCE: exit $r $(tail -2 tx.log)"
    "$FF" -v error -nostdin -re -i tone.flac -t 5 -c:a libmp3lame -f mp3 "icecast://source:wrongpassword@127.0.0.1:18700/no.mp3" > no.log 2>&1; r=$?
    [ $r != 0 ] && ! grep -q wrongpassword no.log && say "ok   icecast, wrong password: exit $r: $(head -1 no.log)" || bad "wrong password: exit $r $(head -2 no.log)"
    # encrypted: by Icecast itself if it has TLS, or by OpenSSL in front of it
    openssl req -x509 -newkey rsa:2048 -nodes -keyout ice.key -out ice.crt -days 2 -subj /CN=localhost -addext subjectAltName=DNS:localhost,IP:127.0.0.1 -addext basicConstraints=critical,CA:FALSE 2> /dev/null
    cat ice.crt ice.key > ice.pem
    if grep -qi "no SSL\|without TLS" ice/error.log || ! ldd "$(command -v icecast2)" | grep -q libssl; then
      way="OpenSSL in front"; socat OPENSSL-LISTEN:18701,reuseaddr,fork,cert=ice.pem,verify=0 TCP:127.0.0.1:18700 > tls.log 2>&1 & t=$!; i="$i $t"
    else
      way="its own TLS"; sed -e "s#<port>18700</port>#<port>18701</port><ssl>1</ssl>#" -e "s#<paths>#<paths><ssl-certificate>$W/ice.pem</ssl-certificate>#" -e "s#error.log#error2.log#" -e "s#access.log#access2.log#" ice.xml > ice2.xml
      icecast2 -c ice2.xml > icecast2.log 2>&1 & i="$i $!"
    fi
    sleep 2
    "$FF" -v error -nostdin -re -i tone.flac -c:a libmp3lame -b:a 96k -tls 1 -ca_file ice.crt -f mp3 "icecast://source:dummypassword@localhost:18701/tls.mp3" > tx.log 2>&1 & p=$!
    sleep 4; timeout 20 ffmpeg -v error -nostdin -y -i "https://localhost:18701/tls.mp3" -t 4 -c copy got.mka > rx.log 2>&1; r=$?
    stop $p; d=$(ffprobe -v error -show_entries format=duration -of csv=p=0 got.mka | cut -d. -f1)
    [ $r = 0 ] && [ "${d:-0}" -ge 3 ] && say "ok   icecast, TLS ($way): $d s heard by ffmpeg" || bad "icecast, TLS ($way): exit $r, $d s: $(tail -2 tx.log) $(tail -2 rx.log) $(tail -2 tls.log)"
    "$FF" -v error -nostdin -re -i tone.flac -t 5 -c:a libmp3lame -tls 1 -f mp3 "icecast://source:dummypassword@localhost:18701/no.mp3" > no.log 2>&1; r=$?
    [ $r != 0 ] && grep -qi certificate no.log && say "ok   icecast, unknown certificate: exit $r: $(head -1 no.log)" || bad "unknown certificate: exit $r $(head -2 no.log)"
    cp ice/error.log icecast.log; for x in $i; do stop $x; done ;;
  esac
done
[ $fail = 0 ] && say "all good" || { for s in $PEERS; do [ -f "$s.log" ] && { echo "--- $s.log"; tail -40 "$s.log"; }; done; }
rm -rf "$W"
exit $fail
