#!/bin/bash
# WHIP output to the Windows build of MediaMTX, pulled again by RTSP; ours at both ends.
#
#   scripts/whip-windows.sh DIRECTORY_OF_FFFMPEG
set -u
FF=$(cd "$1" && pwd)/fffmpeg.exe; FP=$(cd "$1" && pwd)/fffprobe.exe
W=$(mktemp -d); cd "$W" || exit 2
fail=0
for i in 1 2 3; do gh release download -R bluenviron/mediamtx -p '*windows_amd64.zip' -O m.zip --clobber && break; sleep 20; done
7z x -om m.zip > /dev/null || { echo "FAIL: no MediaMTX"; exit 1; }
printf 'logLevel: debug\nrtspTransports: [tcp]\nrtmp: no\nhls: no\nsrt: no\nmoq: no\nwebrtcAddress: :8889\npaths:\n  all_others:\n' > c.yml
m/mediamtx.exe c.yml > server.log 2>&1 & m=$!
sleep 5; grep -m1 MediaMTX server.log
"$FF" -v error -y -f lavfi -i testsrc2=s=1280x720:r=30:d=14 -f lavfi -i sine=1000:r=48000:d=14 -c:v libx264 -preset veryfast -b:v 4M -bf 0 -g 30 -c:a libopus s.mkv || exit 2
# how fast "-re" is without a network, for comparison
paced() { echo "     -re, $1: $("$FF" -nostdin -re "${@:2}" -f null - 2>&1 | tr '\r' '\n' | grep -oE 'frame= *[0-9]+|speed=.*' | tr -s ' \n' ' ' | cut -c1-260)"; }
paced "copy" -i s.mkv -map 0 -c copy -t 5
paced "copy, the picture alone" -i s.mkv -map 0:v -c copy -t 5
paced "decoded" -i s.mkv -map 0:v -t 5
for x in "server_begins" "we_begin -whip_flags dtls_active"; do
  set -- $x; rm -f got.mkv
  "$FF" -v verbose -nostdin -re -i s.mkv -map 0 -c copy "${@:2}" -f whip "http://127.0.0.1:8889/live/$1/whip" > tx.log 2>&1 & p=$!
  sleep 3
  timeout 40 "$FF" -v error -nostdin -y -rtsp_transport tcp -i "rtsp://127.0.0.1:8554/live/$1" -t 5 -map 0 -c copy got.mkv > rx.log 2>&1; r=$?
  wait $p; q=$?
  n=$("$FP" -v error -count_frames -select_streams v -show_entries stream=nb_read_frames -of csv=p=0 got.mkv | tr -dc 0-9)
  a=$("$FP" -v error -count_packets -select_streams a -show_entries stream=nb_read_packets -of csv=p=0 got.mkv | tr -dc 0-9)
  how=$(grep -oE "encrypted with .*|connected after .*|[0-9]+ packets were sent again|speed=[0-9.]*x" <(tr "\r" "\n" < tx.log | tail -1; grep whip: tx.log | grep -v speed) | tr -d '\r' | tr '\n' ',')
  if [ $r$q = 00 ] && [ "${n:-0}" -ge 115 ] && [ "${a:-0}" -ge 230 ]; then echo "ok   mediamtx on Windows, $1: $n pictures decoded, $a packets of sound ($how)"
  else echo "FAIL: $1: exits $q $r, $n pictures, $a sounds ($how) $(tail -4 tx.log) $(tail -3 rx.log)"; fail=1; fi
done
kill $m
[ $fail = 0 ] && echo "all good" || tail -60 server.log
exit $fail
