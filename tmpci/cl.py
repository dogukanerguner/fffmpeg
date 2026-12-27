import subprocess,sys,random,hashlib,collections,os
random.seed(1); d=random.randbytes(96*64*3*2)
A=["colorlevels=rimin=-1:rimax=-1:gimin=-1:gimax=-1:bimin=-1:bimax=-1","colorlevels=rimin=0.2:gimax=0.8:preserve=max","colorlevels=rimin=0.1:rimax=0.9:gomin=0.2:gomax=0.7:bimin=0.3:bomax=0.8","colorbalance=rs=0.3:gm=-0.2:bh=0.4","colorchannelmixer=rr=1.5:rg=-0.5"]
n=int(sys.argv[2])
for b in sys.argv[1].split(','):
    for a in A:
        for th in ([],['-filter_threads','1']):
            c=collections.Counter(); L=[]
            for i in range(0,n,8):
                P=[subprocess.Popen([b,'-v','error','-nostdin',*th,'-f','rawvideo','-pix_fmt','rgb24','-s','96x64','-i','in.raw','-vf',a,'-fps_mode','passthrough','-f','rawvideo','-pix_fmt','rgb24','-'],stdout=subprocess.PIPE) for _ in range(8)]
                for p in P:
                    o=p.communicate()[0]; h=hashlib.md5(o).hexdigest()[:6]; c[h]+=1
                    if c[h]==1: L.append(o)
            info=''
            if len(L)>1:
                x,y=L[0],L[1]; bad=[i for i in range(min(len(x),len(y))) if x[i]!=y[i]]; info=f'lens {len(x)} {len(y)} diff {len(bad)} rows {sorted({i//288 for i in bad})[:70]}'
            print(b[-8:],a[:50],'t1' if th else 'auto',dict(c.most_common(5)),info,flush=True)
