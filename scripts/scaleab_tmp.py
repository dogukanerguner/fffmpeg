import subprocess,time,resource,sys,json,os
B={'main':sys.argv[1],'new':sys.argv[2],'ffmpeg':'ffmpeg'}
def sh(*a): subprocess.run(a,check=True)
sh('ffmpeg','-v','error','-y','-f','lavfi','-i','testsrc2=s=1920x1080:r=30:d=8','-pix_fmt','yuv420p','a.y4m')
sh('ffmpeg','-v','error','-y','-f','lavfi','-i','testsrc2=s=1280x720:r=30:d=8','-pix_fmt','yuv420p','b.y4m')
os.makedirs('png',exist_ok=True)
sh('ffmpeg','-v','error','-y','-i','a.y4m','-frames:v','60','png/%03d.png')
J=[('1080->720 bicubic',['-i','a.y4m','-vf','scale=1280:720']),
('1080->720 lanczos',['-i','a.y4m','-vf','scale=1280:720:flags=lanczos']),
('1080->720 bilinear',['-i','a.y4m','-vf','scale=1280:720:flags=bilinear']),
('1080->540',['-i','a.y4m','-vf','scale=960:540']),
('1080->360',['-i','a.y4m','-vf','scale=640:360']),
('1080->854x480',['-i','a.y4m','-vf','scale=854:480']),
('720->1080 bicubic',['-i','b.y4m','-vf','scale=1920:1080']),
('png->yuv',['-i','png/%03d.png','-pix_fmt','yuv420p']),
('yuv->rgb24',['-i','a.y4m','-pix_fmt','rgb24']),
('720p to 640x360 rgb24',['-i','b.y4m','-vf','scale=640:360','-pix_fmt','rgb24'])]
for th in ([],['-threads','1','-filter_threads','1']):
    print('##',' '.join(th) or 'all cores',flush=True)
    for name,a in J:
        best={}
        for _ in range(9):
            for k,b in B.items():
                r0=resource.getrusage(resource.RUSAGE_CHILDREN); t=time.perf_counter()
                sh(b,'-v','error','-nostdin','-y',*th,*a,'-f','rawvideo','/dev/null')
                w=time.perf_counter()-t; r1=resource.getrusage(resource.RUSAGE_CHILDREN)
                c=r1.ru_utime+r1.ru_stime-r0.ru_utime-r0.ru_stime
                q=best.get(k,(9e9,9e9)); best[k]=(min(q[0],w),min(q[1],c))
        print(f"{name:24s}",'  '.join(f"{k} {v[0]:.3f}/{v[1]:.3f}" for k,v in best.items()),flush=True)
