import subprocess,os,sys,re,random
random.seed(1)
for f,n in (('a1080.yuv',1920*1080*3//2),('a720.yuv',1280*720*3//2)):
    if not os.path.exists(f): open(f,'wb').write(b''.join(random.randbytes(n) for _ in range(10)))
J=[]
for f in ('bicubic','lanczos','bilinear','area','neighbor'):
    J+=[('a1080.yuv','1920','1080','1280:720:flags='+f),('a720.yuv','1280','720','1920:1080:flags='+f)]
J+=[('a1080.yuv','1920','1080',x) for x in ('960:540','640:360','854:480')]
for j in J:
    l=f"{j[1]:>5s}->{j[3]:26s}"
    best={}
    for _ in range(4):
        for b in sys.argv[1:]:
            o=subprocess.run(['./'+b,*j],env=dict(os.environ,RAYON_NUM_THREADS='1',BENCH_ROUNDS='8'),capture_output=True,text=True).stdout
            v=float(re.search(r'net ([\d.]+)',o).group(1)); best[b]=min(best.get(b,9e9),v)
    print(l,' '.join(f"{b} {v:.3f}" for b,v in best.items()),"ms/frame",flush=True)
