#!/bin/bash
# RTSP input against other implementations: packets made by ffmpeg, and real servers.
#
#   scripts/rtsp-servers.sh path/to/fffmpeg [ffmpeg] [mediamtx] [gstreamer] [live555]
#
# What is received has to be a piece of the source: the same pictures and audio packets,
# without holes, sound and picture in step (rtsp-check.py). ffmpeg as the client is measured,
# too, but not judged.
# Needs ffmpeg, python3, docker (mediamtx, live555), sudo for tc, gir1.2-gst-rtsp-server-1.0 with the
# good, bad and ugly plugins. Names and passwords are dummies.
set -u
FF=$(realpath "$1"); shift
PEERS=${*:-ffmpeg mediamtx gstreamer live555}
HERE=$(dirname "$(realpath "$0")")
W=$(mktemp -d); cd "$W" || exit 2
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

# pull NAME SOURCE SECONDS URL [OPTIONS...]; LOSSY=1: pictures may be missing. COMPARE="OPTIONS":
# ffmpeg pulls at the same time, and its sound and picture are the measure for ours.
pull() {
  local name=$1 src=$2 secs=$3 url=$4 r c p= ref= sync= seen; shift 4
  rm -f got.mkv ref.mkv
  if [ -n "${COMPARE:-}" ]; then
    timeout -k 5 $((secs + 30)) ffmpeg -v error -nostdin -y $COMPARE -i "$url" -t "$secs" -map 0 -c copy ref.mkv > ref.log 2>&1 & p=$!
  fi
  timeout -k 5 $((secs + 30)) "$FF" -v verbose -nostdin -y "$@" -i "$url" -t "$secs" -map 0 -c copy got.mkv > rx.log 2>&1; r=$?
  if [ -n "$p" ]; then
    wait $p; ref="exit $?: $(python3 "$HERE/rtsp-check.py" "$src" ref.mkv "$secs" ${LOSSY:+lossy} 2>&1 | tail -1) $(tail -1 ref.log | cut -c1-150)"
    sync=$(echo "$ref" | sed -n 's/.*sound \([-+0-9]*\) ms.*/sync=\1/p')
  fi
  seen=$(python3 "$HERE/rtsp-check.py" "$src" got.mkv "$secs" ${LOSSY:+lossy} $sync); c=$?
  seen="$seen $(grep -oE 'stream [0-9] moved by.*' rx.log | tr '\n' ' ')"
  if [ $r = 0 ] && [ $c = 0 ]; then
    say "ok   $name: $seen; $(grep -oE '[0-9]+ packets received.*' rx.log)"
  else
    bad "$name: exit $r: $seen $(grep -vE 'frame=|^ |rtsp: [A-Z0-9]' rx.log | tail -5 | cut -c1-200 | tr '\n' '|')"
  fi
  [ -n "$ref" ] && say "     ffmpeg as client: $ref"
}

port=18550
# relay NAME SOURCE "ARGUMENTS OF THE RELAY" [OPTIONS...]
relay() {
  local name=$1 src=$2 args=$3 s; shift 3
  port=$((port + 1))
  python3 "$HERE/rtsp-relay.py" "$src" --port $port $args > relay.log 2>&1 & s=$!
  for _ in $(seq 100); do grep -q READY relay.log && break; sleep 0.1; done
  pull "$name" "$src" 8 "rtsp://user:secret@127.0.0.1:$port/live" "$@"
  grep -q TEARDOWN relay.log || bad "$name: no TEARDOWN: $(tail -2 relay.log)"
  kill $s 2> /dev/null; wait $s 2> /dev/null
}

lossy() { # PERCENT COMMAND...
  if sudo tc qdisc replace dev lo root netem loss "$1%" delay 10ms 3ms 2> tc.log; then
    LOSSY=1 "${@:2}"
  else
    say "ok   (skipped: no netem here: $(head -1 tc.log))"
  fi
  sudo tc qdisc del dev lo root 2> /dev/null
}

for s in $PEERS; do
  say "== $s"
  case $s in
  ffmpeg)
    for f in h264-aac h264-opus h265-opus h264-pcma; do
      relay "ffmpeg's packets, $f, TCP" $f.mkv "" -rtsp_transport tcp
      relay "ffmpeg's packets, $f, UDP" $f.mkv "--auth digest"
    done
    relay "no UDP there" h264-aac.mkv "--no-udp --sessions 2 --auth basic"
    relay "UDP that does not arrive" h264-aac.mkv "--silent-udp --sessions 2"
    LOSSY=1 relay "1 % loss and packets out of order" h264-aac.mkv "--loss 1 --shuffle" ;;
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
rtspAuthMethods: [basic, digest]
rtmp: no
hls: no
webrtc: no
srt: no
authInternalUsers:
- user: any
  permissions:
  - action: publish
  - action: read
    path: ~^live/
- user: viewer
  pass: dummypassword
  permissions:
  - action: read
    path: closed
paths:
  all_others:
Y
    chmod a+rx .
    docker run -d --name rtsp-mediamtx --network host -v "$W:/cfg:ro" bluenviron/mediamtx:latest /cfg/mtx.yml > /dev/null || { bad "$s does not start"; continue; }
    sleep 4; u=rtsp://127.0.0.1:8554
    # a new publisher every time, so that the end of the source does not come into it
    from() { # FILE PATH PULL...
      ffmpeg -v error -nostdin -re -i "$1.mkv" -map 0 -c copy -f rtsp -rtsp_transport tcp "$u/$2" 2> "feed.log" & local p=$!
      sleep 2.5; "${@:3}"
      kill $p 2> /dev/null; wait $p 2> /dev/null; sleep 0.5
    }
    for f in h264-aac h264-opus bframes-aac h265-opus h264-pcma; do
      COMPARE="-rtsp_transport tcp" from $f live/$f pull "mediamtx, $f, TCP" $f.mkv 6 "$u/live/$f" -rtsp_transport tcp
      COMPARE="-rtsp_transport udp" from $f live/$f pull "mediamtx, $f, UDP" $f.mkv 6 "$u/live/$f"
    done
    f=h264-opus
    from $f closed pull "mediamtx, with a password" $f.mkv 5 "rtsp://viewer:dummypassword@127.0.0.1:8554/closed"
    from $f live/$f pull "mediamtx, rtsps with its certificate" $f.mkv 5 "rtsps://localhost:8322/live/$f" -ca_file ca.crt
    from $f live/$f pull "mediamtx, rtsps without looking at the certificate" $f.mkv 5 "rtsps://127.0.0.1:8322/live/$f" -tls_verify 0
    refused() { # NAME URL
      timeout -k 5 30 "$FF" -v error -nostdin -i "$2" -t 1 -f null - > no.log 2>&1; local r=$?
      if [ $r != 0 ] && [ $r != 124 ] && ! grep -q wrongpassword no.log; then say "ok   mediamtx: $1: exit $r: $(head -1 no.log | cut -c1-200)"; else bad "$1: exit $r $(tail -2 no.log)"; fi
    }
    refused "wrong password" "rtsp://viewer:wrongpassword@127.0.0.1:8554/closed"
    refused "no password" "$u/closed"
    refused "no such stream" "$u/live/none"
    refused "unknown certificate" "rtsps://127.0.0.1:8322/live/none"
    from $f live/$f lossy 1 pull "mediamtx, 1 % loss, UDP" $f.mkv 7 "$u/live/$f"
    from $f live/$f lossy 1 pull "mediamtx, 1 % loss, TCP" $f.mkv 7 "$u/live/$f" -rtsp_transport tcp
    # longer than a session lives without a word from the client
    ffmpeg -v error -nostdin -re -stream_loop -1 -i h264-aac.mkv -map 0 -c copy -f rtsp -rtsp_transport tcp "$u/live/long" 2> feed.log & p=$!
    sleep 3
    timeout -k 5 130 "$FF" -v error -nostdin -y -rtsp_transport udp -i "$u/live/long" -t 90 -map 0 -c copy long.mkv > long.log 2>&1; r=$?
    n=$(ffprobe -v error -count_packets -select_streams v -show_entries stream=nb_read_packets -of csv=p=0 long.mkv | tr -dc 0-9)
    [ $r = 0 ] && [ "${n:-0}" -ge 2640 ] && say "ok   mediamtx: 90 seconds over UDP, $n pictures" || bad "90 seconds: exit $r, $n pictures $(tail -2 long.log)"
    kill $p; wait $p 2> /dev/null
    docker logs rtsp-mediamtx > $s.log 2>&1; docker rm -f rtsp-mediamtx > /dev/null
    grep ERR $s.log && bad "mediamtx logged errors" ;;
  gstreamer)
    cat > gst.py <<P
import gi
gi.require_version("Gst", "1.0"); gi.require_version("GstRtspServer", "1.0")
from gi.repository import Gst, GstRtspServer, GLib
Gst.init(None)
server = GstRtspServer.RTSPServer(); server.set_service("18600")
def mount(path, file, video, audio):
    f = GstRtspServer.RTSPMediaFactory()
    f.set_launch(f"( filesrc location=$W/{file}.mkv ! matroskademux name=d d. ! queue ! {video} pt=96 name=pay0 d. ! queue ! {audio} pt=97 name=pay1 )")
    server.get_mount_points().add_factory(path, f)
mount("/aac", "h264-aac", "h264parse ! rtph264pay config-interval=0", "aacparse ! rtpmp4gpay")
mount("/opus", "h264-opus", "h264parse ! rtph264pay aggregate-mode=zero-latency config-interval=-1", "opusparse ! rtpopuspay")
mount("/h265", "h265-opus", "h265parse ! rtph265pay", "opusparse ! rtpopuspay")
server.attach(None); print("READY", flush=True); GLib.MainLoop().run()
P
    python3 gst.py > gstreamer.log 2>&1 & g=$!
    sleep 4; u=rtsp://127.0.0.1:18600
    for x in "aac h264-aac" "opus h264-opus" "h265 h265-opus"; do
      set -- $x
      COMPARE="-rtsp_transport tcp" pull "gstreamer, $2, TCP" $2.mkv 6 "$u/$1" -rtsp_transport tcp
      COMPARE="-rtsp_transport udp" pull "gstreamer, $2, UDP" $2.mkv 6 "$u/$1"
    done
    kill $g; wait $g 2> /dev/null ;;
  live555)
    mkdir -p files && cp h264-aac.mkv h264-opus.mkv files/
    # (Ubuntu has no package of it any more)
    docker run -d --name rtsp-live555 --network host -v "$W/files:/files:ro" -w /files debian:11 \
      sh -c "apt-get -qq update && apt-get -qq install -y livemedia-utils && exec live555MediaServer" > /dev/null
    for _ in $(seq 60); do docker logs rtsp-live555 > live555.log 2>&1; grep -q rtsp:// live555.log && break; sleep 2; done
    grep -q rtsp:// live555.log || { say "ok   (skipped: live555 does not start: $(tail -1 live555.log))"; docker rm -f rtsp-live555 > /dev/null; continue; }
    u=$(grep -oE 'rtsp://[^ <]*/' live555.log | head -1); say "     serves at ${u:=rtsp://127.0.0.1:8554/}"
    for f in h264-aac h264-opus; do
      COMPARE="-rtsp_transport tcp" pull "live555, $f, TCP" $f.mkv 6 "$u$f.mkv" -rtsp_transport tcp
      COMPARE="-rtsp_transport udp" pull "live555, $f, UDP" $f.mkv 6 "$u$f.mkv"
    done
    docker logs rtsp-live555 > live555.log 2>&1; docker rm -f rtsp-live555 > /dev/null ;;
  esac
done
[ $fail = 0 ] && say "all good" || { for s in $PEERS; do [ -f "$s.log" ] && { echo "--- $s.log"; tail -40 "$s.log"; }; done; }
rm -rf "$W"
exit $fail
