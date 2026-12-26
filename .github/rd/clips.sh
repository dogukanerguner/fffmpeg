#!/bin/bash
# clips.sh DIR: public test clips as raw I420 (first N frames only), and a drawn screen capture
set -e; D=$1; mkdir -p $D; cd $D
g() { # name w h frames
  [ -s $1.yuv ] && return
  n=$(( ($2*$3*3/2+6)*$4 + 400 ))
  curl -sfL --retry 4 -r 0-$n -o t.y4m https://media.xiph.org/video/derf/y4m/$5
  ffmpeg -nostdin -v error -y -i t.y4m -frames:v $4 -pix_fmt yuv420p -f rawvideo $1.yuv || true
  rm -f t.y4m; ls -la $1.yuv
}
g crowd_1080 1920 1080 60 crowd_run_1080p50.y4m
g rush_1080 1920 1080 60 rush_hour_1080p25.y4m
g ducks_720 1280 720 60 ducks_take_off_420_720p50.y4m
g four_720 1280 720 100 FourPeople_1280x720_60.y4m
[ -s screen_720.yuv ] || python3 - <<'P'
import random
from PIL import Image, ImageDraw, ImageFont
random.seed(5); W,H,N=1280,720,90
f=ImageFont.load_default()
words='let mut fn impl for while match return self struct pub use crate 0x1f 255 => -> :: && || // TODO buffer frame packet stream index width height'.split()
lines=[('    '*random.randrange(4))+' '.join(random.choice(words) for _ in range(random.randrange(3,16))) for _ in range(400)]
cols=[(220,220,220),(120,180,255),(255,170,90),(140,220,140)]
page=Image.new('RGB',(900,400*14),(30,30,34)); d=ImageDraw.Draw(page)
for i,l in enumerate(lines):
    d.text((46,i*14),l,font=f,fill=cols[len(l)%4]); d.text((6,i*14),str(i+1),font=f,fill=(110,110,110))
side=Image.new('RGB',(380,H),(245,245,245)); s=ImageDraw.Draw(side)
for i in range(48): s.text((14,i*15),' '.join(random.choice(words) for _ in range(5)),font=f,fill=(40,40,40))
out=open('screen_720.rgb','wb'); y=0
for n in range(N):
    im=Image.new('RGB',(W,H)); 
    if 20<=n<50: y+=9            # scroll
    if n==70: y+=1400            # jump
    im.paste(page.crop((0,y,900,y+H)),(0,0)); im.paste(side,(900,0))
    q=ImageDraw.Draw(im); q.rectangle((1000,300,1230,420),fill=(60,120,220)) if n>=60 else None
    if n%16<8: q.rectangle((300,400,302,412),fill=(255,255,255))
    cx,cy=200+n*8,650-n*5; q.polygon([(cx,cy),(cx,cy+16),(cx+11,cy+11)],fill=(255,255,255),outline=(0,0,0))
    out.write(im.tobytes())
out.close()
P
if [ -s screen_720.rgb ]; then ffmpeg -nostdin -v error -y -f rawvideo -pix_fmt rgb24 -s 1280x720 -i screen_720.rgb -pix_fmt yuv420p -f rawvideo screen_720.yuv; rm screen_720.rgb; fi
ls -la
