import subprocess,time,resource,sys,os
B={'v030':sys.argv[1],'main':sys.argv[2],'new':sys.argv[3],'ffmpeg':'ffmpeg'}
def sh(*a): subprocess.run(a,check=True)
sh('ffmpeg','-v','error','-y','-f','lavfi','-i','testsrc2=s=1920x1080:r=30:d=8','-pix_fmt','yuv420p','a.y4m')
sh('ffmpeg','-v','error','-y','-f','lavfi','-i','testsrc2=s=1280x720:r=30:d=8','-pix_fmt','yuv420p','b.y4m')
sh('ffmpeg','-v','error','-y','-i','a.y4m','-frames:v','120','-pix_fmt','yuv420p10le','-strict','-1','c.y4m')
sh('ffmpeg','-v','error','-y','-i','a.y4m','-frames:v','120','-pix_fmt','rgb24','-f','rawvideo','a.rgb')
os.makedirs('png',exist_ok=True)
sh('ffmpeg','-v','error','-y','-i','a.y4m','-frames:v','60','png/%03d.png')
def s(i,wh,fl=''): return ['-i',i,'-vf','scale='+wh+(':flags='+fl if fl else '')]
RGB=['-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-i','a.rgb']
J=[]
for fl in ('bicubic','bilinear','lanczos','area','neighbor'):
    J+=[('1080->720 '+fl,s('a.y4m','1280:720',fl)),('720->1080 '+fl,s('b.y4m','1920:1080',fl))]
J+=[('1080->540',s('a.y4m','960:540')),('1080->360',s('a.y4m','640:360')),('1080->854x480',s('a.y4m','854:480')),
('png->yuv420p',['-i','png/%03d.png','-pix_fmt','yuv420p']),
('rgb24->yuv420p',RGB+['-pix_fmt','yuv420p']),
('yuv420p->rgb24',['-i','a.y4m','-pix_fmt','rgb24']),
('yuv420p->bgra',['-i','a.y4m','-pix_fmt','bgra']),
('720->640x360 rgb24',['-i','b.y4m','-vf','scale=640:360','-pix_fmt','rgb24']),
('10 bit 1080->720',s('c.y4m','1280:720')),
('10 bit -> 8 bit',['-i','c.y4m','-pix_fmt','yuv420p']),
('copy (no filter)',['-i','a.y4m'])]
import re
J=[j for j in J if re.search(os.environ.get('JOBS',''),j[0])]
n=int(os.environ.get('RUNS','9'))
for th in ([],):
    print('##',' '.join(th) or 'all cores','(wall / user+sys / sys, best of %d)'%n,flush=True)
    for name,a in J:
        best={}
        for _ in range(n):
            for k,b in B.items():
                r0=resource.getrusage(resource.RUSAGE_CHILDREN); t=time.perf_counter()
                p=subprocess.run([b,'-v','error','-nostdin','-y',*th,*a,'-f','rawvideo','/dev/null'])
                w=time.perf_counter()-t; r1=resource.getrusage(resource.RUSAGE_CHILDREN)
                if p.returncode: w=9
                sy=r1.ru_stime-r0.ru_stime; c=r1.ru_utime-r0.ru_utime+sy
                q=best.get(k,(9e9,9e9,9e9,9e9)); best[k]=(min(q[0],w),min(q[1],c),min(q[2],sy),min(q[3],r1.ru_minflt-r0.ru_minflt))
        print(f"{name:20s}",'  '.join(f"{k} {v[0]:.3f}/{v[1]:.3f}/{v[2]:.3f}/{v[3]//1000}k" for k,v in best.items()),flush=True)
