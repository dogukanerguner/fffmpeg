#!/bin/bash
# Live streaming against real RTMP servers in containers.
#
#   scripts/rtmp-servers.sh path/to/fffmpeg [mediamtx] [nginx] [srs]
#
# For each server: fffmpeg publishes in real time (stream copy and re-encode; rtmps where
# the server has it), the system ffmpeg pulls the stream back while it runs, and the other
# way round. Checked: exit statuses, codecs, that what was pulled decodes without errors
# and has the frames that went by, and that the server's log has no protocol errors.
# Needs docker, ffmpeg, ffprobe, openssl. Stream names are dummies.
set -u
FF=$(realpath "$1"); shift
SERVERS=${*:-mediamtx nginx srs}
W=$(mktemp -d); cd "$W" || exit 2
SECS=12 # published
PULL=6  # pulled back meanwhile
fail=0
say() { echo "$*"; }
bad() { echo "FAIL: $*"; fail=1; }

ffmpeg -v error -y -f lavfi -i testsrc2=s=1280x720:r=30:d=$SECS -f lavfi -i sine=f=440:r=44100:d=$SECS \
  -c:v libx264 -preset veryfast -b:v 3000k -g 30 -bf 2 -c:a aac -b:a 128k -shortest src.mp4 || exit 2
openssl req -x509 -newkey rsa:2048 -nodes -keyout server.key -out server.crt -days 2 -subj /CN=localhost \
  -addext "subjectAltName=DNS:localhost,IP:127.0.0.1" -addext "basicConstraints=critical,CA:FALSE" 2>/dev/null
chmod 644 server.key server.crt

# (docker answers on the port a little before the server does)
wait_port() { for _ in $(seq 100); do (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null && { sleep 3; return 0; }; sleep 0.2; done; return 1; }

# check NAME FILE: H.264 and AAC, decodes cleanly, the seconds that were asked for
check() {
  local c v a
  c=$(ffprobe -v error -count_packets -show_entries stream=codec_name,nb_read_packets -of csv=p=0 "$2" | sort | tr '\n' ' ')
  v=$(echo "$c" | tr ' ' '\n' | sed -n 's/^h264,//p'); a=$(echo "$c" | tr ' ' '\n' | sed -n 's/^aac,//p')
  # (a server may send sound at once and pictures from the next key frame, a second later)
  if [ "${v:-0}" -lt $((PULL * 30 - 32)) ] || [ "${v:-0}" -gt $((PULL * 30 + 4)) ] || [ "${a:-0}" -lt $((PULL * 42)) ]; then
    bad "$1: got '$c'"; return
  fi
  local e; e=$(ffmpeg -v error -i "$2" -f null - 2>&1 | grep -v "non monotonically")
  [ -z "$e" ] || { bad "$1: decoding: $(echo "$e" | head -3)"; return; }
  # presentation times without holes: consecutive pictures a frame apart (but for the very
  # end, where -t cuts between a P picture and the B pictures shown before it)
  local gap; gap=$(ffprobe -v error -select_streams v -show_entries packet=pts_time -of csv=p=0 "$2" | sort -n |
    awk '{t[NR]=$1} END {
      for (i=2; i<=NR && t[i]<t[NR]-0.2; i++) if (t[i]-t[i-1]>0.04 || t[i]<=t[i-1]) g=g " " t[i-1] "-" t[i]
      print g==""?"ok":g}')
  [ "$gap" = ok ] || { bad "$1: holes at $gap"; return; }
  say "ok   $1: video $v, audio $a packets"
}

# run NAME PUBLISHER PUBLISH_ARGS PUBLISH_URL PLAYER PLAY_URL
run() {
  local name=$1 pub=$2 args=$3 to=$4 play=$5 from=$6
  timeout -k 5 60 $pub -hide_banner -v error -nostdin -re -i src.mp4 $args -f flv "$to" 2> pub.log & local p=$!
  sleep 3 # MediaMTX looks at a stream for a while before it offers it
  timeout -k 5 30 $play -hide_banner -v error -nostdin -y -i "$from" -t $PULL -c copy out.flv 2> play.log & local q=$!
  wait $p; local rp=$?
  wait $q; local rq=$?
  [ $rp = 0 ] || { bad "$name: publisher exit $rp: $(head -2 pub.log)"; return; }
  [ $rq = 0 ] || { bad "$name: player exit $rq: $(head -2 play.log)"; return; }
  check "$name" out.flv || true
}

ENC="-c:v libx264 -preset veryfast -b:v 3000k -maxrate 3000k -bufsize 6000k -g 30 -c:a aac -b:a 128k -ar 44100"

suite() { # NAME PORT APP
  local n=$1 u=rtmp://127.0.0.1:$2/$3
  run "$n: fffmpeg publishes (copy), ffmpeg pulls" "$FF" "-c copy" "$u/a1" ffmpeg "$u/a1"
  run "$n: fffmpeg publishes (encode), ffmpeg pulls" "$FF" "$ENC" "$u/a2" ffmpeg "$u/a2"
  run "$n: ffmpeg publishes, fffmpeg pulls" ffmpeg "-c copy" "$u/a3" "$FF" "$u/a3"
  run "$n: fffmpeg publishes, fffmpeg pulls" "$FF" "-c copy" "$u/a4" "$FF" "$u/a4"
}

for s in $SERVERS; do
  say "== $s"
  case $s in
  mediamtx)
    docker run -d --rm --name rt-mediamtx -p 19350:1935 -p 19360:1936 -v "$W:/certs:ro" \
      -e MTX_RTMPENCRYPTION=optional -e MTX_RTMPSERVERCERT=/certs/server.crt -e MTX_RTMPSERVERKEY=/certs/server.key \
      bluenviron/mediamtx:latest > /dev/null || { bad "$s does not start"; continue; }
    wait_port 19350; wait_port 19360
    suite mediamtx 19350 live
    run "mediamtx: fffmpeg publishes over rtmps" "$FF" "-c copy -ca_file server.crt" rtmps://localhost:19360/live/s1 \
      ffmpeg rtmp://127.0.0.1:19350/live/s1
    run "mediamtx: fffmpeg pulls over rtmps" "$FF" "-c copy" rtmp://127.0.0.1:19350/live/s2 \
      "$FF -tls_verify 0" rtmps://localhost:19360/live/s2
    docker logs rt-mediamtx > $s.log 2>&1; docker rm -f rt-mediamtx > /dev/null
    grep -E "ERR|invalid|unsupported" $s.log && bad "mediamtx logged errors" ;;
  nginx)
    cat > nginx.conf <<'CONF'
worker_processes 1;
error_log /dev/stderr info;
events { worker_connections 64; }
rtmp { server { listen 1935; chunk_size 4096; application live { live on; record off; publish_notify on; } } }
CONF
    docker run -d --rm --name rt-nginx -p 19351:1935 -v "$W/nginx.conf:/etc/nginx/nginx.conf:ro" \
      tiangolo/nginx-rtmp:latest > /dev/null || { bad "$s does not start"; continue; }
    wait_port 19351
    suite nginx-rtmp 19351 live
    # the end of the stream ends the player
    "$FF" -v error -nostdin -re -i src.mp4 -t 5 -c copy -f flv rtmp://127.0.0.1:19351/live/e1 2> pub.log & p=$!
    sleep 1.5
    timeout -k 5 30 "$FF" -v error -nostdin -y -i rtmp://127.0.0.1:19351/live/e1 -c copy out.flv 2> play.log; r=$?
    wait $p
    [ $r = 0 ] && say "ok   nginx-rtmp: the player ends with the stream" || bad "player at the end of the stream: exit $r: $(head -2 play.log)"
    # an application that does not exist: refused, with an exit status
    $FF -v error -i src.mp4 -c copy -f flv rtmp://127.0.0.1:19351/nosuchapp/x 2> refuse.log
    r=$?; [ $r != 0 ] && say "ok   nginx-rtmp: wrong application, exit $r: $(head -1 refuse.log | cut -c1-160)" || bad "wrong application accepted"
    docker logs rt-nginx > $s.log 2>&1; docker rm -f rt-nginx > /dev/null
    grep -E "\[(error|crit|alert)\]" $s.log | grep -v nosuchapp && bad "nginx logged errors" ;;
  srs)
    docker run -d --rm --name rt-srs -p 19352:1935 -p 19380:8080 ossrs/srs:5 ./objs/srs -c conf/http.flv.live.conf \
      > /dev/null || { bad "$s does not start"; continue; }
    wait_port 19352; wait_port 19380
    suite srs 19352 live
    run "srs: fffmpeg publishes, ffmpeg pulls HTTP-FLV" "$FF" "-c copy" rtmp://127.0.0.1:19352/live/h1 \
      ffmpeg http://127.0.0.1:19380/live/h1.flv
    docker logs rt-srs > $s.log 2>&1; docker rm -f rt-srs > /dev/null
    grep -E "\[(ERROR|error)\]" $s.log | head -5 && say "(srs log lines above are shown, not judged)" ;;
  esac
done
[ $fail = 0 ] && say "all good" || { for s in $SERVERS; do echo "--- $s.log"; tail -40 "$s.log"; done; }
rm -rf "$W"
exit $fail
