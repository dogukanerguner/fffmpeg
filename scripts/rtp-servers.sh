#!/bin/bash
# RTP, RTSP output and Icecast output against other implementations.
#
#   scripts/rtp-servers.sh path/to/fffmpeg [ffmpeg] [gstreamer] [mediamtx] [live555] [icecast]
#
# ffmpeg      rtp:// with a session description, RTP/MPEG-TS and RTSP publishing, both ways
# gstreamer   the same with its elements; its RTSP server through an HTTP tunnel and by multicast
# mediamtx    publishing over TCP, UDP and TLS, with passwords; pulling by multicast
# live555     an HTTP tunnel
# icecast     a source for it, and what a listener gets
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
  else bad "$1: exit $4: $seen $(grep -vE 'frame=|^ ' "$5" | tail -4 | cut -c1-200 | tr '\n' '|')"; fi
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
# session NAME SENDER RECEIVER SOURCE: two rtp:// outputs, and the description of both. LATE=1:
# the receiver comes when the sender is running already.
session() {
  local s r; port=$((port + 10)); rm -f s.sdp got.mkv
  local out=(-map 0:v -c copy -f rtp "rtp://127.0.0.1:$port" -map 0:a -c copy -f rtp "rtp://127.0.0.1:$((port + 4))" -sdp_file s.sdp)
  [ -z "${LATE:-}" ] && "$2" -v error -nostdin -y -t 0.1 -i "$4" "${out[@]}" > /dev/null 2>&1
  timeout -k 5 60 "$3" -v error -nostdin -y -protocol_whitelist file,udp,rtp -i "$([ -n "${LATE:-}" ] && while [ ! -s s.sdp ]; do sleep 0.1; done; echo s.sdp)" -t 5 -map 0 -c copy got.mkv > rx.log 2>&1 & r=$!
  [ -z "${LATE:-}" ] && sleep 1.5
  "$2" -v error -nostdin -re -i "$4" "${out[@]}" > tx.log 2>&1 & s=$!
  wait $r; r=$?
  stop $s
  [ "$3" = ffmpeg ] && set -- "$@" hole
  judge "$1" "$4" 5 $r rx.log "${@:5}"
}

# publish NAME SENDER RECEIVER SOURCE TRANSPORT: to an input that listens
publish() {
  local r; port=$((port + 10)); rm -f got.mkv
  timeout -k 5 40 "$3" -v error -nostdin -y -listen_timeout 20 -rtsp_flags listen -i "rtsp://127.0.0.1:$port/live" -t 5 -map 0 -c copy got.mkv > rx.log 2>&1 & r=$!
  sleep 2
  timeout -k 5 40 "$2" -v error -nostdin -re -i "$4" -map 0 -c copy -rtsp_transport "$5" -f rtsp "rtsp://127.0.0.1:$port/live" > tx.log 2>&1
  wait $r; r=$?
  judge "$1" "$4" 5 $r rx.log $([ "$3" = ffmpeg ] && echo hole)
}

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
    done ;;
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
        # (B pictures: it shifts them against the sound; that ours are in step on the wire is checked by rtp-reports.py)
        set -- "$1" $([ "$1" = bframes-aac ] && echo anysync hole)
        if [ "$tx" = ffmpeg ]; then SHOWN=1 judge "the same by ffmpeg" "$1.mkv" 5 0 rx.log
        else judge "rtp, $1, ours to gstreamer${2:+ (sound: $2)}" "$1.mkv" 5 0 rx.log "${@:2}"; fi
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
    cat > gst.py <<P
import gi
gi.require_version("Gst", "1.0"); gi.require_version("GstRtspServer", "1.0"); gi.require_version("GstRtsp", "1.0")
from gi.repository import Gst, GstRtspServer, GstRtsp, GLib
Gst.init(None)
server = GstRtspServer.RTSPServer(); server.set_service("18610")
def mount(path, multicast):
    f = GstRtspServer.RTSPMediaFactory()
    f.set_launch("( filesrc location=$W/h264-opus.mkv ! matroskademux name=d d. ! queue ! h264parse ! rtph264pay pt=96 name=pay0 d. ! queue ! opusparse ! rtpopuspay pt=97 name=pay1 )")
    if multicast:
        pool = GstRtspServer.RTSPAddressPool()
        pool.add_range("239.8.8.1", "239.8.8.9", 26000, 26100, 1)
        f.set_address_pool(pool); f.set_protocols(GstRtsp.RTSPLowerTrans.UDP_MCAST)
    server.get_mount_points().add_factory(path, f)
mount("/any", False); mount("/group", True)
server.attach(None); print("READY", flush=True); GLib.MainLoop().run()
P
    python3 gst.py > gstreamer.log 2>&1 & g=$!
    sleep 4
    for x in "http any" "udp_multicast group"; do
      set -- $x; rm -f got.mkv; go=; [ "$1" = udp_multicast ] && go=apart && apart true
      host=127.0.0.1; [ -n "$go" ] && host=10.77.0.1
      $go timeout -k 5 40 "$FF" -v verbose -nostdin -y -rtsp_transport "$1" -i "rtsp://$host:18610/$2" -t 5 -map 0 -c copy got.mkv > rx.log 2>&1
      judge "gstreamer's server, $1" h264-opus.mkv 5 $? rx.log
      rm -f got.mkv
      $go timeout -k 5 40 ffmpeg -v error -nostdin -y -rtsp_transport "$1" -i "rtsp://$host:18610/$2" -t 5 -map 0 -c copy got.mkv > rx.log 2>&1
      SHOWN=1 judge "gstreamer's server, $1, ffmpeg" h264-opus.mkv 5 $? rx.log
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
    # (B pictures: the server moves them against the sound, whoever sends; see rtp-reports.py)
    CHECK=anysync PULL="$FF -rtsp_transport tcp" to "publishing to mediamtx, bframes-aac, tcp, pulled by us (sound: anysync)" "$FF" bframes-aac.mkv $u live/b
    SHOWN=1 PULL="$FF -rtsp_transport tcp" to "the same published by ffmpeg" ffmpeg bframes-aac.mkv $u live/bf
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
    cp ice/error.log icecast.log; stop $i ;;
  esac
done
[ $fail = 0 ] && say "all good" || { for s in $PEERS; do [ -f "$s.log" ] && { echo "--- $s.log"; tail -40 "$s.log"; }; done; }
rm -rf "$W"
exit $fail
