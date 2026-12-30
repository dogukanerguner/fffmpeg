#!/bin/bash
# WHIP to MediaMTX through a bad network, with several builds in turns so that they can be compared.
#
#   scripts/whip-loss.sh ROUNDS NAME=path/to/fffmpeg [NAME=path/to/fffmpeg ...]
#
# First 2, 5 and 10 % of the UDP packets get lost (both ways, netem): how many of the pictures of ten
# seconds arrive as they are in the source. Then how long it takes to connect with 10 % lost. Then there
# is room for 1.5 Mbit/s for half a minute (tbf), while libx264 is set to 4, or a stream of 4 is copied:
# what comes before, during and after that. Needs docker, sudo, ffmpeg.
set -u
ROUNDS=$1; shift
HERE=$(dirname "$(realpath "$0")")
BUILDS=(); for b in "$@"; do BUILDS+=("${b%%=*}=$(realpath "${b#*=}")"); done
W=$(mktemp -d); chmod a+rx "$W"; cd "$W" || exit 2
u=http://127.0.0.1:8889/live r=rtsp://127.0.0.1:8554/live
udp_only() {
  sudo tc qdisc replace dev lo root handle 1: prio && sudo tc qdisc replace dev lo parent 1:3 handle 30: "$@" &&
    sudo tc filter replace dev lo protocol ip parent 1: prio 1 u32 match ip protocol 17 0xff flowid 1:3 || echo "no tc"
}
free() { sudo tc qdisc del dev lo root 2> /dev/null; }
stop() { kill "$1" 2> /dev/null; wait "$1" 2> /dev/null; }
clip() { ffmpeg -v error -y -f lavfi -i "testsrc2=s=1280x720:r=30:d=$2,noise=alls=12:allf=t" -f lavfi -i "sine=f=440:r=48000:d=$2,aeval=val(0)*(0.6+0.4*sin(t*2.7)):c=same" "${@:3}" -c:a libopus "$1"; }
clip fast.mkv 20 -g 30 -c:v libx264 -preset veryfast -b:v 4M -maxrate 4M -bufsize 4M -bf 0
clip slow.mkv 20 -g 30 -c:v libx264 -preset veryfast -b:v 800k -maxrate 800k -bufsize 800k -bf 0
clip large.mkv 90 -g 60 -c:v libx264 -preset veryfast -b:v 4M -maxrate 4M -bufsize 4M -bf 0
clip busy.mkv 90 -g 60 -c:v libx264 -preset ultrafast -crf 20
for i in 1 2 3; do docker pull -q bluenviron/mediamtx:latest > /dev/null && break; sleep 20; done
docker run -d --name whip-loss --network host bluenviron/mediamtx:latest > /dev/null; sleep 4
docker logs whip-loss 2>&1 | grep -m1 MediaMTX

for round in $(seq "$ROUNDS"); do
  BUILDS=("${BUILDS[@]:1}" "${BUILDS[0]}") # (nobody is always the first)
  for clip in fast slow; do
    for loss in 2 5 10; do
      for b in "${BUILDS[@]}"; do
        n=${b%%=*} p=$clip-$loss-${b%%=*}-$round; rm -f got.mkv
        udp_only netem loss $loss% limit 100000
        "${b#*=}" -v verbose -nostdin -re -i $clip.mkv -map 0 -c copy -f whip $u/$p/whip > tx.log 2>&1 & t=$!
        # (with losses the handshake takes its time, and before that there is nothing to read)
        for _ in $(seq 150); do grep -q 'connected after' tx.log && break; sleep 0.1; done; sleep 3
        timeout -k 5 40 ffmpeg -v quiet -nostdin -y -rtsp_transport tcp -i $r/$p -t 10 -map 0 -c copy got.mkv
        stop $t; free
        echo "     $n-$clip, loss $loss: $(python3 "$HERE/rtsp-check.py" $clip.mkv got.mkv 10 anysync lossy 2>&1 | tail -1 | cut -c1-170) ($(grep -oE "[0-9]+ packets were sent again|stream of their own" tx.log | tr '\n' ' '))"
      done
    done
  done
done
udp_only netem loss 10% limit 100000
for b in "${BUILDS[@]}"; do
  for i in $(seq $((ROUNDS * 10))); do
    timeout -s INT -k 5 20 "${b#*=}" -v verbose -nostdin -i slow.mkv -t 0.5 -map 0 -c copy -f whip $u/shake-$i/whip 2>&1 | tr '\r' '\n' | grep -m1 -oE 'connected after [0-9]+' | cut -d' ' -f3
  done | sort -n | awk -v n="${b%%=*}" -v all=$((ROUNDS * 10)) '{t[NR] = $1; late += $1 > 1000} END {print "     " n ", connecting with 10 % lost: " NR " of " all " did, half within " t[int((NR + 1) / 2)] " ms, 9 of 10 within " t[int(NR * 0.9)] ", the slowest " t[NR] "; " late + 0 " took more than a second"}'
done
free
echo "     (4 Mbit/s wanted, room for 1.5 from second 20 to 50)"
for round in $(seq $(((ROUNDS + 1) / 2))); do
 for how in x264 copy; do
  for b in "${BUILDS[@]}"; do
    n=${b%%=*}-$how p=room-${b%%=*}-$how-$round
    case $how in
      x264) codec=(-i busy.mkv -map 0 -c:v libx264 -preset veryfast -b:v 4M -maxrate 4M -bufsize 4M -g 60 -c:a libopus) ;;
      copy) codec=(-i large.mkv -map 0 -c copy) ;;
    esac
    "${b#*=}" -v verbose -nostdin -re "${codec[@]}" -f whip $u/$p/whip > tx.log 2>&1 & t=$!
    sleep 5; s=$SECONDS
    for phase in before during after; do
      case $phase in during) udp_only tbf rate 1500kbit burst 20kb latency 400ms; sleep 5 ;; after) free; sleep 10 ;; esac
      timeout -k 5 40 ffmpeg -v quiet -nostdin -y -rtsp_transport tcp -i $r/$p -t 14 -map 0 -c copy got.mkv
      errors=$(ffmpeg -v error -i got.mkv -map 0:v -f null - 2>&1 | grep -c .)
      seen=$(ffprobe -v quiet -select_streams v -count_packets -show_entries stream=nb_read_packets -of csv=p=0 got.mkv)
      size=$(ffprobe -v quiet -select_streams v -show_entries packet=size -of csv=p=0 got.mkv | tr -d , | awk '{s+=$1} END {print int(s*8/14000)}')
      echo "     $n, $phase ($((SECONDS - s)) s): ${seen:-0} of 420 pictures, $errors complaints of the decoder, $size kbit/s"
    done
    free; stop $t
    tr '\r' '\n' < tx.log | grep -E "whip: (the network takes|every picture|[0-9]+ packets were)" | cut -c1-120 | sed 's/^/       /' | head -14
  done
 done
done
docker logs whip-loss 2>&1 | grep -E "lost" | tail -3
docker rm -f whip-loss > /dev/null
rm -rf "$W"
exit 0
