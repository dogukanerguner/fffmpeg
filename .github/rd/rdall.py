"""rdall.py out.json jobs set clip...   clip=path:w:h:fps:n ; computes everything, prints BD tables"""
import importlib.util,sys,json,os,concurrent.futures as cf
W=os.environ.get('WT','/Users/dogukanerguner/development/fffmpeg-work/h264enc')
s=importlib.util.spec_from_file_location('rd',W+'/scripts/h264enc-rd.py'); rd=importlib.util.module_from_spec(s); s.loader.exec_module(rd)
Q='21,25,29,33'.split(','); QO='27,31,35,39'.split(','); TH=os.environ.get('TH','1')
X={f'x264-{p}{"-"+t if t else ""}':('x264',f'-preset {p} {"-tune "+t if t else ""} -threads {TH} -crf {{q}}',Q) for p in ('ultrafast','superfast','veryfast','medium') for t in ('','psnr','ssim') if not(p=='superfast' and t)}
O={'openh264':('cli',f'-c\\:v libopenh264 -threads {TH} -qp {{q}}',QO),'openh264-low':('cli',f'-c\\:v libopenh264 -preset ultrafast -threads {TH} -qp {{q}}',QO)}
F={f'fff-{p}':('fff',f'preset={p} threads={TH} crf={{q}}',Q) for p in ('ultrafast','superfast','veryfast','faster','fast','medium','slow')}
F.update({f'fff-{p}-{t}':('fff',f'preset={p} tune={t} threads={TH} crf={{q}}',Q) for p in ('ultrafast','superfast','veryfast','medium') for t in ('psnr','ssim')})
ALL={**X,**O,**F}
out,jobs,sel=sys.argv[1:4]
names=[n for n in ALL if sel=='all' or any(n==k or (k.endswith('*') and n.startswith(k[:-1])) for k in sel.split(','))]
res=json.load(open(out)) if os.path.exists(out) else {}
for c in sys.argv[4:]:
    path,w,h,fps,n=c.split(':'); key=os.path.basename(path)
    R=res.setdefault(key,{})
    with cf.ThreadPoolExecutor(int(jobs)) as ex:
        fs={(nm,q):ex.submit(rd.measure,path,int(w),int(h),fps,int(n),ALL[nm][0],ALL[nm][1],q,f'{key}_{nm}_{q}') for nm in names for q in ALL[nm][2]}
        for nm in names: R[nm]=[p for p in (fs[(nm,q)].result() for q in ALL[nm][2]) if p]
    json.dump(res,open(out,'w'))
    refs=os.environ.get('REFS','x264-ultrafast,x264-veryfast,x264-veryfast-psnr,x264-veryfast-ssim,openh264').split(',')
    print(f'### {key}   BD-rate psnr-avg/psnr-y/ssim vs: '+' | '.join(refs))
    for nm in [k for k in R if R[k]]:
        print(f'{nm:22s}'+' | '.join('/'.join(f'{rd.bd_rate(R[r],R[nm],i):+6.1f}' for i in(1,2,3)) for r in refs if r in R)+f' | cpu {sum(p[4] for p in R[nm]):6.2f}s kbps {R[nm][0][0]:.0f}..{R[nm][-1][0]:.0f} Y {R[nm][0][2]:.1f}..{R[nm][-1][2]:.1f}',flush=True)
