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

# --- streams that change on the way, a stream of unknown type, late clocks -----------------------
"${F[@]}" -f lavfi -i testsrc2=s=64x64:r=25:d=0.2 "${H264[@]}" -g 5 part1.h264
"${F[@]}" -f lavfi -i testsrc2=s=96x48:r=25:d=0.2 "${H264[@]}" -g 5 part2.h264
cat part1.h264 part2.h264 > resize.h264
"${F[@]}" -i audio.wav -t 0.3 -ar 48000 -ac 1 -c:a aac -aac_pns 0 part2.aac
"${F[@]}" -i audio.wav -t 0.3 -c:a aac -aac_pns 0 part1.aac
cat part1.aac part2.aac > params.aac
"${F[@]}" -i part1.aac -c copy part1.ts
"${F[@]}" -i part2.aac -c copy part2.ts
cat part1.ts part2.ts > params.ts
"${F[@]}" -i audio.wav -t 0.3 -c:a ac3 part1.ac3
"${F[@]}" -i a51.wav -t 0.3 -c:a ac3 part2.ac3
cat part1.ac3 part2.ac3 > params.ac3
"${F[@]}" -i src.mp4 -c copy -output_ts_offset 10 late10.ts
"${F[@]}" -i src.mp4 -c copy -output_ts_offset 14 late14.ts
# the audio of src.ts as stream type 0x99, with contents that no decoder knows
python3 - <<'EOF_PY'
import random

random.seed(1)
d = bytearray(open("src.ts", "rb").read())


def crc(b):
    c = 0xFFFFFFFF
    for x in b:
        c ^= x << 24
        for _ in range(8):
            c = ((c << 1) ^ 0x04C11DB7) & 0xFFFFFFFF if c & 0x80000000 else c << 1
    return c


for o in range(0, len(d), 188):
    pid = (d[o + 1] & 31) << 8 | d[o + 2]
    p = o + 4 + (1 + d[o + 4] if d[o + 3] & 0x20 else 0)
    if pid == 0x1000:
        p += 1 + d[p]
        end = p + 3 + ((d[p + 1] & 15) << 8 | d[p + 2]) - 4
        q = p + 12 + ((d[p + 10] & 15) << 8 | d[p + 11])
        while q < end:
            if d[q] == 0x0F:
                d[q] = 0x99
            q += 5 + ((d[q + 3] & 15) << 8 | d[q + 4])
        d[end : end + 4] = crc(d[p:end]).to_bytes(4, "big")
    elif pid == 0x101:
        if d[o + 1] & 0x40:
            p += 9 + d[p + 8]
        for k in range(p, o + 188):
            d[k] = random.randrange(256)
open("unknown.ts", "wb").write(d)
EOF_PY
# a layout without a channel configuration: AAC with a program config element
"${F[@]}" -f lavfi -i "aevalsrc=0.3*sin(440*2*PI*t)|0.3*sin(660*2*PI*t)|0.3*sin(880*2*PI*t)|0.3*sin(1100*2*PI*t):c=quad:s=48000:d=3" -c:a aac -b:a 256k quad.m4a
"${F[@]}" -i quad.m4a -c copy quad.aac

# --- MPEG-2 video and program streams ----------------------------------------------------
M2=(-f lavfi -i testsrc2=s=352x288:r=25:d=6 -f lavfi -i "sine=f=440:r=48000:d=6" -pix_fmt yuv420p -q:v 3 -bf 2)
"${F[@]}" "${M2[@]}" -c:v mpeg2video -c:a mp2 m2.mpg
"${F[@]}" "${M2[@]}" -c:v mpeg1video -c:a mp2 m1.mpg
"${F[@]}" "${M2[@]}" -c:v mpeg2video -c:a ac3 m2.vob
"${F[@]}" "${M2[@]}" -c:v mpeg2video -c:a pcm_s16le m2.mxf
"${F[@]}" -f lavfi -i testsrc2=s=352x288:r=25:d=2,setfield=tff -c:v mpeg2video -pix_fmt yuv422p -flags +ildct+ilme -q:v 3 -bf 2 m2i.ts

# --- MPEG-4 part 2 video -------------------------------------------------------------------
M4=(-f lavfi -i testsrc2=s=352x288:r=25:d=3 -pix_fmt yuv420p -c:v mpeg4 -q:v 4 -bf 2)
"${F[@]}" "${M4[@]}" -flags +mv4 m4.avi
"${F[@]}" "${M4[@]}" -flags +mv4+qpel -mpeg_quant 1 m4q.mp4
"${F[@]}" "${M4[@]}" -flags +ilme+ildct m4i.mkv
"${F[@]}" "${M4[@]}" -flags +bitexact -vtag XVID m4x.avi

# --- H.265 without chroma, and in RGB --------------------------------------------------------
H265=(-c:v libx265 -x265-params log-level=none)
for f in gray gray10le; do
  "${F[@]}" -f lavfi -i testsrc2=s=256x256:r=25 -frames:v 5 -vf "crop=200:99:exact=1,format=$f" "${H265[@]}" "h265-$f.mkv" || true
done
for f in gbrp gbrp10le; do
  "${F[@]}" -f lavfi -i testsrc2=s=200x100:r=25 -frames:v 5 -vf "format=$f" "${H265[@]}" "h265-$f.mkv" || true
done

# --- The screen a video was made for: HDR10 in the pictures and in the container, Dolby Vision ----
HDR=log-level=none:colorprim=9:transfer=16:colormatrix=9
HDR+=":master-display=G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,1):max-cll=1000,400"
"${F[@]}" -f lavfi -i testsrc2=s=160x96:r=25 -frames:v 10 -pix_fmt yuv420p10le -c:v libx265 \
  -x265-params "$HDR" hdr10.hevc || true
"${F[@]}" -i hdr10.hevc -c:v libx265 -x265-params log-level=none hdr10.mp4 || true
"${F[@]}" -i hdr10.hevc -c:v libx265 -x265-params log-level=none hdr10.mkv || true
# (the record of profile 8.1 behind hvcC; the sample table comes last in the file, so no offset changes)
python3 - <<'EOF_PY' || true
import struct
d = bytearray(open('hdr10.mp4', 'rb').read())
at, kind, path = 0, b'', []
ahead = {b'moov': 8, b'trak': 8, b'mdia': 8, b'minf': 8, b'stbl': 8, b'stsd': 16, b'hev1': 86}
while kind != b'hvcC':
    size, kind = struct.unpack('>I4s', d[at:at + 8])
    if kind in ahead:
        path.append(at)
        at += ahead[kind]
    else:
        at += size
for p in path:
    d[p:p + 4] = struct.pack('>I', struct.unpack('>I', d[p:p + 4])[0] + 32)
d[at:at] = struct.pack('>I4s', 32, b'dvvC') + bytes([1, 0, 16, 37, 16]) + bytes(19)
open('dovi.mp4', 'wb').write(d)
EOF_PY
"${F[@]}" -i dovi.mp4 -c copy dovi.mkv || true

# --- Sound that begins before 0, next to pictures without reordering and alone --------------------
"${F[@]}" -f lavfi -i testsrc2=s=160x96:r=25:d=3 -f lavfi -i "sine=f=440:r=48000:d=3" -c:v libx264 -bf 0 -g 25 \
  -pix_fmt yuv420p -c:a aac nob.mp4
"${F[@]}" -i nob.mp4 -vn -c copy lead.m4a
