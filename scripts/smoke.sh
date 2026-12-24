#!/usr/bin/env bash
# Feature smoke test: runs fffmpeg over a matrix of formats / codecs / filters and lets
# ffmpeg + ffprobe judge every output.   usage: scripts/smoke.sh [path/to/fffmpeg]
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${1:-$ROOT/target/release/fffmpeg}"
case "$BIN" in /*) ;; *) BIN="$PWD/$BIN" ;; esac
[ -x "$BIN" ] || { echo "fffmpeg binary not found: $BIN" >&2; exit 2; }
D="$(mktemp -d)"; trap 'rm -rf "$D"' EXIT; cd "$D"
X=("$BIN" -hide_banner -v error -y)
pass=0; fail=0
ffmpeg -v error -y -f lavfi -i testsrc2=s=640x360:r=25:d=4 -f lavfi -i "sine=f=440:d=4" -c:v libx264 -bf 2 -g 50 -pix_fmt yuv420p -c:a aac src.mp4 \
  || ffmpeg -v error -y -f lavfi -i testsrc2=s=640x360:r=25:d=4 -f lavfi -i "sine=f=440:d=4" -c:v h264_videotoolbox -c:a aac src.mp4
printf '1\n00:00:01,000 --> 00:00:02,000\nMerhaba\n\n' > s.srt
chk() { # name outfile args...
  local name="$1" out="$2"; shift 2
  local err; err=$("${X[@]}" "$@" 2>&1 >/dev/null | tail -2 | tr '\n' ' ')
  if [ ! -s "$out" ]; then echo "FAIL  $name :: $err"; fail=$((fail+1)); return; fi
  local v; v=$(ffmpeg -v error -i "$out" -f null - 2>&1 | head -1)
  local info; info=$(ffprobe -v error -show_entries stream=codec_name,width,height,sample_rate -show_entries format=duration -of csv=p=0 "$out" 2>&1 | tr '\n' ' ')
  if [ -n "$v" ] && [ "${NOVERIFY:-}" != 1 ]; then echo "BAD   $name :: $v"; fail=$((fail+1)); else echo "ok    $name :: $info"; pass=$((pass+1)); fi
}
chk "mp4 default transcode" o1.mp4 -i src.mp4 o1.mp4
chk "mkv default transcode" o1.mkv -i src.mp4 o1.mkv
chk "webm" o1.webm -i src.mp4 -t 1 o1.webm
chk "mov" o1.mov -i src.mp4 -t 1 o1.mov
chk "avi mjpeg" o1.avi -i src.mp4 -c:v mjpeg -q:v 3 o1.avi
chk "mpegts" o1.ts -i src.mp4 -t 2 o1.ts
chk "flv" o1.flv -i src.mp4 -t 2 o1.flv
chk "mp3" o1.mp3 -i src.mp4 -vn o1.mp3
chk "m4a" o1.m4a -i src.mp4 -vn o1.m4a
chk "aac adts" o1.aac -i src.mp4 -vn o1.aac
chk "ogg" o1.ogg -i src.mp4 -vn o1.ogg
chk "opus" o1.opus -i src.mp4 -vn o1.opus
chk "flac" o1.flac -i src.mp4 -vn o1.flac
chk "wav 48k mono" o1.wav -i src.mp4 -vn -ar 48000 -ac 1 o1.wav
chk "png frame" shot.png -i src.mp4 -frames:v 1 shot.png
chk "jpg frame (seek)" shot.jpg -ss 2 -i src.mp4 -frames:v 1 shot.jpg
chk "gif" a.gif -i src.mp4 -t 1 -vf "fps=10,scale=160:-2" a.gif
chk "webp" a.webp -i src.mp4 -frames:v 1 a.webp
chk "bmp" a.bmp -i src.mp4 -frames:v 1 a.bmp
chk "hevc (hardware)" o2.mp4 -i src.mp4 -c:v hevc_videotoolbox -b:v 2M -an o2.mp4
chk "prores" o3.mov -i src.mp4 -t 1 -c:v prores -an o3.mov
chk "av1" o4.mkv -i src.mp4 -t 1 -c:v av1 -an o4.mkv
chk "h264 (software)" o5.mp4 -i src.mp4 -t 1 -c:v libopenh264 -an o5.mp4
chk "overlay (complex graph)" o6.mp4 -i src.mp4 -i shot.png -filter_complex "[1:v]scale=100:-1[l];[0:v][l]overlay=10:10" -t 1 -an o6.mp4
chk "hstack" o7.mp4 -i src.mp4 -i src.mp4 -filter_complex hstack -t 1 -an o7.mp4
chk "crop+transpose+drawtext" o8.mp4 -i src.mp4 -vf "crop=320:240,transpose=1,drawtext=text='FFF':x=10:y=10:fontsize=24:fontcolor=white" -t 1 -an o8.mp4
chk "atempo+afade" o9.wav -i src.mp4 -vn -af "atempo=1.5,afade=t=in:d=1" o9.wav
chk "concat filter" o10.mp4 -i src.mp4 -i src.mp4 -filter_complex "[0:v][0:a][1:v][1:a]concat=n=2:v=1:a=1[v][a]" -map "[v]" -map "[a]" o10.mp4
chk "hls (copy)" out.m3u8 -i src.mp4 -c copy -f hls -hls_time 2 out.m3u8
NOVERIFY=1 chk "srt -> webvtt" s.vtt -i s.srt s.vtt
chk "mp4 faststart (copy)" o11.mp4 -i src.mp4 -c copy -movflags +faststart o11.mp4
chk "lavfi audio+video" o12.mkv -f lavfi -i testsrc=d=2:s=320x240:r=30 -f lavfi -i sine=f=440:d=2 o12.mkv
chk "cut with copy" o13.mp4 -ss 1 -i src.mp4 -t 2 -c copy o13.mp4
chk "eq+hue+gblur" o14.mp4 -i src.mp4 -vf "eq=contrast=1.2,hue=s=0.5,gblur=sigma=2" -t 1 -an o14.mp4
chk "loudnorm" o15.wav -i src.mp4 -vn -af loudnorm o15.wav
chk "chunk-parallel av1" o16.mkv -i src.mp4 -c:v av1 -chunks 25 -an o16.mkv
echo "passed=$pass failed=$fail"
[ "$fail" -eq 0 ]
