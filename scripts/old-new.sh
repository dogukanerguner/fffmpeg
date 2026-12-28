#!/bin/bash
# TEMP: time and memory of the old and the new build, best of 7, in turn
D=$(mktemp -d); N=$PWD/target/release/fffmpeg; O=$PWD/old/target/release/fffmpeg; cd "$D" || exit 0
ffmpeg -v error -f lavfi -i testsrc2=s=1920x1080:r=30 -vf noise=alls=8:allf=t -t 20 -c:v libx264 -preset veryfast v.mp4
ffmpeg -v error -f lavfi -i "anoisesrc=r=48000:a=0.3" -ac 2 -t 20 a.wav; ffmpeg -v error -i a.wav -c:a aac a.m4a
ffmpeg -v error -i v.mp4 -i a.m4a -c copy av.mkv
ffmpeg -v error -stream_loop 29 -i v.mp4 -c copy lv.mp4; ffmpeg -v error -stream_loop 29 -i a.wav -c:a aac la.m4a
job() {
  local name=$1; shift
  for i in 1 2 3 4 5 6 7; do for b in "old $O" "new $N" "ffmpeg ffmpeg"; do set -- "$@"; w=${b%% *}
    /usr/bin/time -f "%e %M" -o t "${b#* }" -nostdin -y -v error "$@" 2>e || echo "$w failed: $(head -c 200 e)"; echo "$w $(tail -1 t)"; done; done |
  awk -v n="$name" '{if(!($1 in t)||$2<t[$1])t[$1]=$2; if(!($1 in m)||$3>m[$1])m[$1]=$3} END{printf "%-26s old %6.2f s %4d MB | new %6.2f s %4d MB | ffmpeg %6.2f s %4d MB\n",n,t["old"],m["old"]/1024,t["new"],m["new"]/1024,t["ffmpeg"],m["ffmpeg"]/1024}'
}
job "one input, encode" -i av.mkv -c:v libx264 -preset veryfast -c:a aac o.mp4
job "two inputs, encode" -i v.mp4 -i a.wav -c:v libx264 -preset veryfast -c:a aac o.mp4
job "two inputs, medium, 5 s" -i v.mp4 -i a.wav -c:v libx264 -c:a aac -t 5 o.mp4
job "three inputs, encode" -i v.mp4 -i a.wav -i a.m4a -map 0 -map 1 -map 2 -c:v libx264 -preset veryfast -c:a aac o.mkv
job "one input, copy" -i av.mkv -c copy o.mp4
job "two inputs, copy, 10 min" -i lv.mp4 -i la.m4a -c copy o.mkv
job "decode both" -i v.mp4 -i a.wav -f null -
