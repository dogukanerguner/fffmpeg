#!/usr/bin/env bash
# Generates the input media of the compatibility corpus with the real ffmpeg.
# Run by scripts/compat.py in an empty directory; the corpus refers to it as $IN.
set -euo pipefail
F=(ffmpeg -hide_banner -v error -y)
H264=(-c:v libx264 -preset veryfast -pix_fmt yuv420p)

# --- video + audio sources -------------------------------------------------------------
"${F[@]}" -f lavfi -i testsrc2=s=640x360:r=25:d=4 -f lavfi -i "sine=f=440:r=44100:d=4" \
  "${H264[@]}" -bf 2 -g 25 -c:a aac -b:a 128k -ac 2 -metadata title="Compat Source" -metadata artist="FFF" src.mp4
"${F[@]}" -f lavfi -i smptebars=s=640x360:r=25:d=3 -f lavfi -i "sine=f=880:r=44100:d=3" \
  "${H264[@]}" -bf 2 -g 25 -c:a aac -b:a 128k -ac 2 src2.mp4
"${F[@]}" -f lavfi -i testsrc2=s=320x180:r=30:d=10 -f lavfi -i "sine=f=330:r=48000:d=10" \
  "${H264[@]}" -bf 0 -g 30 -c:a aac -b:a 96k -ac 2 long.mp4
"${F[@]}" -f lavfi -i testsrc2=s=360x640:r=30:d=2 "${H264[@]}" -an tall.mp4
"${F[@]}" -f lavfi -i testsrc2=s=640x360:r=25:d=3 "${H264[@]}" -g 25 noaudio.mp4
"${F[@]}" -display_rotation 90 -i tall.mp4 -c copy rot.mp4
"${F[@]}" -f lavfi -i testsrc2=s=1280x720:r=30000/1001:d=2 -f lavfi -i "sine=f=440:r=48000:d=2" \
  "${H264[@]}" -g 60 -c:a aac -ac 2 hd.mp4
"${F[@]}" -i src.mp4 -c copy src.mkv
"${F[@]}" -i src.mp4 -c copy src.ts
"${F[@]}" -i src.mp4 -c copy src.mov
"${F[@]}" -i src.mp4 -c copy -an -bsf:v h264_mp4toannexb src.h264
"${F[@]}" -i src.mp4 -c copy src.flv
"${F[@]}" -i src.mp4 -t 2 -c:v mjpeg -q:v 4 -c:a pcm_s16le mjpeg.avi
"${F[@]}" -i src.mp4 -t 2 -c:v libvpx-vp9 -b:v 300k -c:a libopus src.webm 2>/dev/null || true

# --- subtitles ---------------------------------------------------------------------------
cat > subs.srt <<'EOF'
1
00:00:00,500 --> 00:00:01,500
Hello world

2
00:00:02,000 --> 00:00:03,200
Second <i>line</i>
with a break

3
00:00:03,300 --> 00:00:03,900
Üçüncü satır
EOF
"${F[@]}" -i subs.srt subs.ass
"${F[@]}" -i subs.srt subs.vtt

# --- chapters + multi-track --------------------------------------------------------------
cat > chapters.txt <<'EOF'
;FFMETADATA1
title=Chaptered
[CHAPTER]
TIMEBASE=1/1000
START=0
END=1500
title=Intro
[CHAPTER]
TIMEBASE=1/1000
START=1500
END=4000
title=Main
EOF
"${F[@]}" -i src.mp4 -f lavfi -i "sine=f=660:r=44100:d=4" -i subs.srt -i chapters.txt \
  -map 0:v -map 0:a -map 1:a -map 2:s -map_metadata 3 -map_chapters 3 \
  -c:v copy -c:a:0 copy -c:a:1 aac -ac:a:1 1 -c:s srt \
  -metadata:s:a:0 language=eng -metadata:s:a:1 language=fra -metadata:s:a:1 title="Commentary" \
  -metadata:s:s:0 language=eng -disposition:a:0 default -disposition:a:1 0 multi.mkv
"${F[@]}" -i src.mp4 -i subs.srt -i chapters.txt -map 0 -map 1 -map_metadata 2 -map_chapters 2 \
  -c copy -c:s mov_text -metadata:s:s:0 language=eng chap.mp4

# --- audio --------------------------------------------------------------------------------
# tone 0-1.5 s, silence 1.5-2.5 s, quieter tone 2.5-5 s
"${F[@]}" -f lavfi -i "aevalsrc='if(lt(t,1.5),0.5*sin(2*PI*440*t),if(lt(t,2.5),0,0.25*sin(2*PI*660*t)))|if(lt(t,1.5),0.4*sin(2*PI*550*t),if(lt(t,2.5),0,0.2*sin(2*PI*770*t)))':s=44100:d=5" \
  -c:a pcm_s16le audio.wav
"${F[@]}" -f lavfi -i "sine=f=300:r=16000:d=3" -ac 1 -c:a pcm_s16le mono16k.wav
"${F[@]}" -f lavfi -i "sine=f=500:r=48000:d=3" -ac 2 -c:a pcm_s16le a48.wav
"${F[@]}" -f lavfi -i "sine=f=500:r=48000:d=2" -ac 6 -c:a pcm_s16le a51.wav
"${F[@]}" -f lavfi -i "sine=f=1000:r=44100:d=2" -ac 2 -c:a pcm_s24le a24.wav
"${F[@]}" -i audio.wav -c:a libmp3lame -b:a 128k -metadata title="Tone" -metadata artist="FFF" -metadata album="Compat" audio.mp3
"${F[@]}" -i audio.wav -c:a flac -metadata title="Tone" -metadata artist="FFF" audio.flac
"${F[@]}" -i audio.wav -c:a aac -b:a 128k -metadata title="Tone" audio.m4a
"${F[@]}" -i audio.wav -c:a aac -b:a 128k audio.aac
"${F[@]}" -i a48.wav -c:a libopus -b:a 96k audio.opus
"${F[@]}" -i audio.wav -c:a libopus -b:a 96k audio.ogg
"${F[@]}" -i audio.wav -f s16le -c:a pcm_s16le raw.pcm
"${F[@]}" -i audio.wav -f f32le -c:a pcm_f32le raw.f32

# --- images ---------------------------------------------------------------------------------
"${F[@]}" -i src.mp4 -frames:v 1 -update 1 img.png
"${F[@]}" -i src.mp4 -frames:v 1 -q:v 2 -update 1 img.jpg
"${F[@]}" -f lavfi -i "color=c=red@0.6:s=100x50:d=1,format=rgba" -frames:v 1 -update 1 logo.png
mkdir -p frames
"${F[@]}" -i src.mp4 -frames:v 25 frames/f_%03d.png
"${F[@]}" -i src.mp4 -frames:v 25 -q:v 3 frames/j_%04d.jpg
"${F[@]}" -i src.mp4 -t 1 -vf "fps=10,scale=160:-1" anim.gif
"${F[@]}" -i src.mp4 -frames:v 25 -vf scale=320:240 -pix_fmt yuv420p -f rawvideo raw.yuv
"${F[@]}" -i src.mp4 -frames:v 10 -vf scale=160:120 -pix_fmt rgb24 -f rawvideo raw.rgb
"${F[@]}" -i src.mp4 -frames:v 25 -vf scale=320:240 -pix_fmt yuv420p raw.y4m

# --- analysis material ------------------------------------------------------------------------
# 1 s picture, 1 s black, 1 s picture
"${F[@]}" -f lavfi -i "testsrc2=s=320x240:r=25:d=3,drawbox=enable='between(t,1,2)':t=fill:c=black" \
  "${H264[@]}" -g 25 black.mp4 2>/dev/null || \
"${F[@]}" -f lavfi -i "testsrc2=s=320x240:r=25:d=1" -f lavfi -i "color=black:s=320x240:r=25:d=1" \
  -filter_complex "[0][1][0]concat=n=3" "${H264[@]}" -g 25 black.mp4
"${F[@]}" -f lavfi -i "testsrc2=s=640x200:r=25:d=2" -vf "pad=640:360:0:80:black" "${H264[@]}" letterbox.mp4

# --- concat lists -------------------------------------------------------------------------------
printf "file 'src.mp4'\nfile 'src.mp4'\n" > list_same.txt
printf "file 'src.mp4'\nfile 'src2.mp4'\n" > list.txt
printf "file 'audio.wav'\nfile 'audio.wav'\n" > list_wav.txt
printf "file 'src.mp4'\ninpoint 1\noutpoint 2\nfile 'src2.mp4'\nduration 2\n" > list_points.txt
printf "file 'frames/f_001.png'\nduration 0.5\nfile 'frames/f_010.png'\nduration 0.5\nfile 'frames/f_020.png'\nduration 0.5\nfile 'frames/f_020.png'\n" > list_img.txt
