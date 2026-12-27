import subprocess,sys,random,array,math
F=sys.argv[1]; O='target/release/fffmpeg'
print('==',subprocess.run([F,'-version'],capture_output=True,text=True).stdout.split('\n')[0])
random.seed(1)
def pic(sf,w,h,noise):
    if noise:
        n=len(subprocess.run([F,'-v','error','-f','lavfi','-i',f'color=s={w}x{h}','-frames:v','1','-pix_fmt',sf,'-f','rawvideo','-'],capture_output=True).stdout)
        d=random.randbytes(n)
        if '10le' in sf: d=array.array('H',[v&1023 for v in array.array('H',d)]).tobytes()
        return d
    return subprocess.run([F,'-v','error','-f','lavfi','-i',f'testsrc2=s={w}x{h}','-frames:v','1','-pix_fmt',sf,'-f','rawvideo','-'],capture_output=True).stdout
def run(b,cpu,sf,w,h,vf,df,d,flags):
    if vf and flags: vf=vf+(':flags=' if 'flags' not in vf else '+')+flags
    a=[b]+(['-cpuflags','0'] if cpu else [])+['-v','error','-nostdin','-filter_threads','1','-f','rawvideo','-pix_fmt',sf,'-s',f'{w}x{h}','-i','pipe:0']
    if vf: a+=['-vf',vf]
    elif flags: a+=['-sws_flags',flags]
    r=subprocess.run(a+['-pix_fmt',df,'-f','rawvideo','-'],input=d,capture_output=True)
    return r.stdout
def cmp(a,b,w):
    if a==b: return 'same'
    if len(a)!=len(b): return 'size'
    if w: a,b=array.array('H',a),array.array('H',b)
    d=[abs(p-q) for p,q in zip(a,b)]; s=sum(v*v for v in d)/len(d); m=1023 if w else 255
    return f'{10*math.log10(m*m/s):.1f}dB/{max(d)}'
C=[('yuv420p','scale=640:360:flags=bicubic','yuv420p'),('yuv420p','scale=640:360:flags=bilinear','yuv420p'),('yuv420p','scale=640:360:flags=lanczos','yuv420p'),('yuv420p','scale=640:360:flags=area','yuv420p'),('yuv420p','scale=640:360:flags=neighbor','yuv420p'),('yuv420p','scale=1280:720:flags=bicubic','yuv420p'),
('yuv420p','scale=640:360:flags=bicubic','rgb24'),('rgb24','scale=640:360:flags=bicubic','yuv420p'),('yuv420p',None,'rgb24'),('yuv420p',None,'bgra'),('yuv444p',None,'rgb24'),('rgb24',None,'yuv420p'),('bgr24',None,'yuv420p'),('rgb24',None,'yuv444p'),('yuv422p',None,'yuv420p'),('yuv420p',None,'yuv444p'),('nv12','scale=640:360:flags=bicubic','nv12'),
('yuv420p10le','scale=640:360:flags=bicubic','yuv420p10le'),('yuv420p10le',None,'yuv420p'),('yuv420p10le',None,'rgb24'),('yuv420p','scale=640:360:flags=bicubic','yuv420p10le')]
V=[('default',0,''),('bitexact',0,'bitexact'),('accurate_rnd',0,'accurate_rnd'),('both',0,'accurate_rnd+bitexact'),('cpuflags0',1,''),('cpu0+both',1,'accurate_rnd+bitexact')]
print(' '*52,*(f'{v[0]:>14s}' for v in V))
for sf,vf,df in C:
    for noise in (0,1):
        d=pic(sf,960,540,noise); o=run(O,0,sf,960,540,vf,df,d,'')
        print(f"{sf}>{df} {vf or ''} {'noise' if noise else 'test'}".ljust(52),*(f"{cmp(run(F,c,sf,960,540,vf,df,d,fl),o,'10' in df):>14s}" for _,c,fl in V),flush=True)
