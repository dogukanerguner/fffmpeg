#!/bin/bash
# WHIP output against other implementations of WebRTC.
#
#   scripts/whip-servers.sh path/to/fffmpeg [mediamtx] [gstreamer] [aiortc]
#
# mediamtx    pion: pulled again by RTSP; with TLS, passwords, a restart, and lost packets; through a
#             TURN server (coturn) by UDP, TCP and TLS, also while nothing else gets through
# gstreamer   webrtcbin: libnice, OpenSSL, libsrtp (whip-gst.py, whip-gst.c)
# aiortc      its own ICE, OpenSSL, libsrtp (whip-server.py); with lost packets
#
# What arrives has to be a piece of the source, without holes, sound and picture in step
# (rtsp-check.py). Needs ffmpeg, python3, docker and sudo (mediamtx), a C compiler and GStreamer with
# its development files, the good and bad plugins and libnice, aiortc and aiohttp. Names and passwords are dummies.
set -u
FF=$(realpath "$1"); shift
PEERS=${*:-mediamtx gstreamer aiortc}
HERE=$(dirname "$(realpath "$0")")
W=$(mktemp -d); chmod a+rx "$W"; cd "$W" || exit 2
fail=0
say() { echo "$*"; }
bad() { echo "FAIL: $*"; fail=1; }
stop() { kill "$1" 2> /dev/null; wait "$1" 2> /dev/null; }
source_file() { ffmpeg -v error -y -f lavfi -i testsrc2=s=1280x720:r=30:d=14 -f lavfi -i "sine=f=440:r=48000:d=14,aeval=val(0)*(0.6+0.4*sin(t*2.7)):c=same" -g 30 "${@:2}" "$1" || exit 2; }
H264="-c:v libx264 -preset veryfast -b:v 4M"
source_file h264-opus.mkv $H264 -bf 0 -c:a libopus
source_file slow-opus.mkv -c:v libx264 -preset veryfast -b:v 800k -maxrate 800k -bufsize 200k -bf 0 -c:a libopus
source_file baseline-opus.mkv $H264 -profile:v baseline -c:a libopus -ac 2
source_file bframes-opus.mkv $H264 -bf 2 -c:a libopus

# judge NAME SOURCE EXIT LOG [ARGUMENTS OF THE CHECK]
judge() {
  local seen c
  seen=$(python3 "$HERE/rtsp-check.py" "$2" got.mkv 5 "${@:5}" 2>&1); c=$?
  seen=$(echo "$seen" | tail -1)
  if [ "$3" = 0 ] && [ "$c" = 0 ]; then say "ok   $1: $seen"
  else bad "$1: exit $3: $seen $(grep -vE 'frame=|^ ' "$4" | tail -6 | cut -c1-250 | tr '\n' '|')"; fi
}
noted() { grep -oE "encrypted with .*|connected after .*|stream of their own|server reports what arrives|the network takes about [0-9]+ kbit/s|[0-9]+ packets were sent again|[0-9]+ packets came when they were asked for again" "$1" | tr '\n' ',' | sed 's/^/     (/; s/,$/)\n/'; }
# refused NAME WORDS URL [OPTIONS]: it fails quickly, says why, and shows no password
refused() {
  timeout 30 "$FF" -v error -nostdin -re -i "${SRC:-h264-opus.mkv}" -t 5 -map 0 -c copy "${@:4}" -f whip "$3" > no.log 2>&1; local r=$?
  if [ $r != 0 ] && [ $r != 124 ] && grep -q "$2" no.log && ! grep -q wrongpassword no.log; then say "ok   $1: exit $r: $(head -1 no.log | cut -c1-220)"
  else bad "$1: exit $r: $(tail -2 no.log)"; fi
}

for s in $PEERS; do
  say "== $s"
  case $s in
  mediamtx)
    openssl req -x509 -newkey rsa:2048 -nodes -keyout ca.key -out ca.crt -days 2 -subj "/CN=test CA" 2> /dev/null
    openssl req -newkey rsa:2048 -nodes -keyout server.key -out server.csr -subj /CN=localhost 2> /dev/null
    printf 'subjectAltName=DNS:localhost,IP:127.0.0.1\nbasicConstraints=CA:FALSE\n' > ext
    openssl x509 -req -in server.csr -CA ca.crt -CAkey ca.key -CAcreateserial -days 2 -extfile ext -out server.crt 2> /dev/null
    chmod a+r server.key
    conf() {
      local ice="${5:-}"
      [ -z "$ice" ] || ice="webrtcICEServers2: [{url: '$ice', username: me, password: dummypassword, clientOnly: yes}]"
      cat <<Y
logLevel: debug
rtspAddress: :$1
rtspTransports: [tcp]
rtmp: no
hls: no
srt: no
moq: no
webrtcAddress: :$2
webrtcEncryption: $3
webrtcServerKey: /cfg/server.key
webrtcServerCert: /cfg/server.crt
webrtcLocalUDPAddress: :$4
$ice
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
    }
    conf 8554 8889 no 8189 > a.yml; conf 8564 8899 yes 8199 'turn:127.0.0.1:3478?transport=tcp' > b.yml
    for i in 1 2 3; do docker pull -q bluenviron/mediamtx:latest && break; sleep 20; done
    for x in a b; do docker run -d --name whip-$x --network host -v "$W:/cfg:ro" bluenviron/mediamtx:latest /cfg/$x.yml > /dev/null || bad "mediamtx does not start"; done
    sleep 4; docker logs whip-a 2>&1 | grep -m1 MediaMTX
    # to NAME SOURCE URL PATH RTSP_PORT [OPTIONS]; ENC: instead of a copy
    to() {
      local p r; rm -f got.mkv
      "$FF" -v verbose -nostdin -re -i "$2" -map 0 ${ENC:--c copy} "${@:6}" -f whip "$3/$4/whip" > tx.log 2>&1 & p=$!
      sleep 2.5
      timeout -k 5 40 ffmpeg -v error -nostdin -y -rtsp_transport tcp -i "rtsp://127.0.0.1:$5/$4" -t 5 -map 0 -c copy got.mkv > rx.log 2>&1; r=$?
      stop $p
    }
    u=http://127.0.0.1:8889
    for f in h264-opus baseline-opus; do to "" $f.mkv $u live/$f 8554; judge "mediamtx, $f" $f.mkv $? tx.log anysync hole; noted tx.log; done
    to "" h264-opus.mkv $u live/active 8554 -whip_flags dtls_actpass; judge "mediamtx, it begins the handshake" h264-opus.mkv $? tx.log anysync hole; noted tx.log
    to "" h264-opus.mkv $u live/rtx 8554 -whip_flags rtx; judge "mediamtx, room for a stream of repetitions" h264-opus.mkv $? tx.log anysync hole; noted tx.log
    to "" h264-opus.mkv "http://camera:dummypassword@127.0.0.1:8889" closed 8554; judge "mediamtx, user and password" h264-opus.mkv $? tx.log anysync hole
    to "" h264-opus.mkv $u closed 8554 -authorization camera:dummypassword; judge "mediamtx, the same as a token" h264-opus.mkv $? tx.log anysync hole
    grep -q dummypassword tx.log && bad "the token is in the log"
    to "" h264-opus.mkv https://localhost:8899 live/tls 8564 -ca_file ca.crt; judge "mediamtx, https" h264-opus.mkv $? tx.log anysync hole
    refused "mediamtx: wrong password" 401 $u/closed/whip -authorization camera:wrongpassword
    refused "mediamtx: unknown certificate" certificate https://localhost:8899/live/no/whip
    SRC=bframes-opus.mkv refused "B pictures as they are" "bf 0" $u/live/b/whip
    # encoded here, few key pictures: whoever comes gets one because the server asks for it
    "$FF" -v verbose -nostdin -re -i h264-opus.mkv -map 0 -c:v libx264 -preset veryfast -g 600 -c:a libopus -f whip $u/live/enc/whip > tx.log 2>&1 & p=$!
    sleep 5; n=$(timeout 30 ffprobe -v error -rtsp_transport tcp -read_intervals %+3 -count_frames -select_streams v -show_entries stream=nb_read_frames,has_b_frames -of csv=p=0 rtsp://127.0.0.1:8554/live/enc)
    stop $p; k=$(grep -c "asks for a key picture" tx.log)
    [ "${n%%,*}" = 0 ] && [ "${n##*,}" -gt 40 ] && [ "$k" -gt 0 ] && say "ok   mediamtx, libx264 and libopus, no -bf given: B pictures, pictures: $n; key pictures asked for: $k" || bad "encoded: $n, asked $k: $(tail -3 tx.log)"
    # what is lost is sent again
    ffmpeg -hide_banner -h muxer=whip 2>&1 | head -1
    # (MediaMTX waits for a missing packet until 64 others have come: at 4 Mbit/s that is not long)
    for x in "2 h264-opus" "10 h264-opus" "2 slow-opus" "10 slow-opus"; do
      set -- $x; l=$1
      sudo tc qdisc replace dev lo root handle 1: prio && sudo tc qdisc replace dev lo parent 1:3 handle 30: netem loss $l% &&
        sudo tc filter replace dev lo protocol ip parent 1: prio 1 u32 match ip protocol 17 0xff flowid 1:3 || bad "no netem"
      to "" $2.mkv $u live/lossy-$2-$l 8554; judge "mediamtx, $2, $l% of UDP lost" $2.mkv $? tx.log anysync lossy; noted tx.log
      sudo tc qdisc del dev lo root
    done
    # and we watch (WHEP)
    source_file hevc-pcmu.mkv -c:v libx265 -preset ultrafast -b:v 2M -bf 0 -x265-params log-level=error -c:a pcm_mulaw -ar 8000 -ac 1
    source_file h264-pcma.mkv $H264 -bf 0 -c:a pcm_alaw -ar 8000 -ac 1
    for x in "h264-opus 0" "slow-opus 0" "hevc-pcmu 0" "h264-pcma 0" "h264-opus 5" "slow-opus 5"; do
      set -- $x; l=$2 f=$1; rm -f got.mkv
      [ $l = 0 ] || sudo tc qdisc replace dev lo root handle 1: prio && [ $l = 0 ] || sudo tc qdisc replace dev lo parent 1:3 handle 30: netem loss $l% &&
        [ $l = 0 ] || sudo tc filter replace dev lo protocol ip parent 1: prio 1 u32 match ip protocol 17 0xff flowid 1:3
      ffmpeg -v error -nostdin -re -i $f.mkv -map 0 -c copy -f rtsp -rtsp_transport tcp rtsp://127.0.0.1:8554/live/watch-$f-$l > tx.log 2>&1 & p=$!
      sleep 2.5
      timeout -k 5 40 "$FF" -v verbose -nostdin -y -f whep -i $u/live/watch-$f-$l/whep -t 5 -map 0 -c copy got.mkv > rx.log 2>&1; r=$?
      stop $p; [ $l = 0 ] || sudo tc qdisc del dev lo root
      judge "whep from mediamtx, $f, $l% lost" $f.mkv $r rx.log anysync $([ $l = 0 ] && echo hole || echo lossy); noted rx.log
    done
    timeout 20 "$FF" -v error -nostdin -f whep -i $u/live/nobody/whep -t 1 -f null - > no.log 2>&1; r=$?
    [ $r != 0 ] && [ $r != 124 ] && say "ok   whep, no such stream: exit $r: $(head -1 no.log | cut -c1-160)" || bad "whep, no such stream: exit $r: $(tail -2 no.log)"
    # through a TURN server
    printf '%s\n' listening-ip=127.0.0.1 relay-ip=127.0.0.1 listening-port=3478 tls-listening-port=5349 lt-cred-mech user=me:dummypassword realm=here \
      allow-loopback-peers cert=/cfg/server.crt pkey=/cfg/server.key verbose log-file=stdout > turn.conf
    for i in 1 2 3; do docker pull -q coturn/coturn:latest && break; sleep 20; done
    docker run -d --name whip-turn --network host -v "$W:/cfg:ro" coturn/coturn:latest -c /cfg/turn.conf > /dev/null || bad "coturn does not start"
    sleep 3; only="-ice_transport_policy relay" login=me:dummypassword@
    for x in "turn:${login}127.0.0.1:3478" "turn:${login}127.0.0.1:3478?transport=tcp" "turns:${login}localhost:5349"; do
      to "" h264-opus.mkv $u live/turn 8554 $only -ice_server "$x" -ca_file ca.crt; judge "mediamtx, only through TURN, ${x/$login/}" h264-opus.mkv $? tx.log anysync hole; noted tx.log
      grep -oE "the way goes through .*|the server (knows about|does not take another).*" tx.log | sed 's/^/     /'
      grep -q "way goes through the TURN" tx.log || bad "not through the TURN server"
      grep -q dummypassword tx.log && bad "the password is in the log"
    done
    refused "TURN: wrong password" "user name and password" $u/live/no/whip $only -ice_server turn:me:wrongpassword@127.0.0.1:3478
    # nothing of ours gets to the server by UDP, and the server itself names the TURN server (TCP)
    sudo iptables -I OUTPUT -p udp --dport 8199 -m owner --uid-owner "$(id -u)" -j DROP || bad "no iptables"
    to "" h264-opus.mkv https://localhost:8899 live/walled 8564 -ca_file ca.crt; judge "mediamtx, no UDP, the server names a TURN server" h264-opus.mkv $? tx.log anysync hole; noted tx.log
    grep -q "way goes through the TURN" tx.log || bad "not through the TURN server: $(grep -i turn tx.log | head -3)"
    sudo iptables -D OUTPUT -p udp --dport 8199 -m owner --uid-owner "$(id -u)" -j DROP
    docker logs whip-turn > turn.log 2>&1; docker rm -f whip-turn > /dev/null; [ $fail = 0 ] || tail -40 turn.log | cut -c1-200
    # the server goes away and comes back
    "$FF" -v warning -nostdin -re -stream_loop -1 -i h264-opus.mkv -t 60 -map 0 -c copy -reconnect 1 -reconnect_delay_max 2 -f whip "$u/live/again/whip" > tx.log 2>&1 & p=$!
    sleep 5; docker restart -t 1 whip-a > /dev/null; n=0; b=$SECONDS
    while [ $((SECONDS - b)) -lt 45 ] && [ "${n:-0}" -lt 40 ]; do
      sleep 1; n=$(timeout 20 ffprobe -v quiet -rtsp_transport tcp -read_intervals %+2 -count_packets -select_streams v -show_entries stream=nb_read_packets -of csv=p=0 "rtsp://127.0.0.1:8554/live/again" | tr -dc 0-9)
    done
    [ "${n:-0}" -ge 40 ] && say "ok   mediamtx: started again while we publish with -reconnect 1: back after $((SECONDS - b)) s" || bad "restart: $n pictures: $(tail -4 tx.log)"
    stop $p
    for x in a b; do docker logs whip-$x >> $s.log 2>&1; docker rm -f whip-$x > /dev/null; done
    grep ERR $s.log && bad "mediamtx logged errors" ;;
  gstreamer)
    gst-inspect-1.0 --version | head -1; port=18100
    cc -o whip-gst "$HERE/whip-gst.c" $(pkg-config --cflags --libs gstreamer-webrtc-1.0 gstreamer-sdp-1.0) || { bad "whip-gst.c"; continue; }
    for x in "h264-opus" "baseline-opus" "h264-opus -whip_flags dtls_actpass" "baseline-opus -map 0:v"; do
      set -- $x; port=$((port + 1)); rm -f got.mkv
      GST_DEBUG=2 timeout -k 5 60 python3 "$HERE/whip-gst.py" $port ./whip-gst got.mkv > $s-$port.log 2>&1 & g=$!
      for _ in $(seq 50); do grep -q ready $s-$port.log && break; sleep 0.2; done
      m="-map 0"; [ $# = 3 ] && [ "$2" = -map ] && m=
      # (without the half second that -re reads at once: its Matroska muxer drops what then has the same time)
      timeout -k 5 40 "$FF" -v verbose -nostdin -re -readrate_initial_burst 0 -i "$1.mkv" -t 7 $m -c copy "${@:2}" -f whip http://127.0.0.1:$port/whip > tx.log 2>&1; r=$?
      wait $g
      if [ -n "$m" ]; then judge "gstreamer, $x" "$1.mkv" $r tx.log
      else n=$(ffprobe -v error -count_frames -show_entries stream=nb_read_frames -of csv=p=0 got.mkv); [ $r = 0 ] && [ "${n:-0}" -gt 180 ] && say "ok   gstreamer, only the picture: $n" || bad "only the picture: exit $r, $n"; fi
      noted tx.log; cat $s-$port.log >> $s.log
    done ;;
  aiortc)
    for x in 0 5 "5 -whip_flags rtx"; do
      l=${x%% *} more=${x#"${x%% *}"}; port=$((18200 + l + ${#more})); timeout -k 5 60 python3 "$HERE/whip-server.py" $port 50 $l > $s-$l.log 2>&1 & g=$!
      for _ in $(seq 100); do grep -q ready $s-$l.log && break; sleep 0.2; done
      timeout -k 5 40 "$FF" -v verbose -nostdin -re -i baseline-opus.mkv -t 7 -map 0 -c copy $more -f whip http://127.0.0.1:$port/whip > tx.log 2>&1; r=$?
      wait $g; line=$(tail -1 $s-$l.log); cat $s-$l.log >> $s.log
      n=$(echo "$line" | python3 -c 'import json,sys; d=json.load(sys.stdin); v, a = d["video"], d["audio"]; print(v["frames"], a["frames"], v["back"] + a["back"], int(d["deleted"]), d["dropped"], d["nacks"])' 2>&1)
      set -- $n
      [ $r = 0 ] && [ "${1:-0}" -ge $((l ? 150 : 205)) ] && [ "${2:-0}" -ge 260 ] && [ "${3:-9}" = 0 ] && [ "${4:-0}" = 1 ] && say "ok   aiortc, $l% lost$more: pictures, sounds, steps back, deleted, dropped, NACKs: $n" || bad "aiortc, $l% lost$more: exit $r: $line $(tail -3 tx.log)"
      noted tx.log
    done ;;
  esac
done
[ $fail = 0 ] && say "all good" || { for s in $PEERS; do [ -f "$s.log" ] && { echo "--- $s.log"; tail -70 "$s.log" | cut -c1-300; }; done; }
sudo -n rm -rf "$W" 2> /dev/null || rm -rf "$W"
exit $fail
