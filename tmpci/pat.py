def pat(t,w=96,h=64):
    seed=(0x12345678 ^ (t*0x9E3779B9)&0xffffffff); o=bytearray(); rb=w*3
    for y in range(h):
        for x in range(rb):
            seed=(seed*1664525+1013904223)&0xffffffff
            v=20+x*160//rb+y*60//h+abs((x+2*y+3*t)%48-24)*2//2+(40 if ((x//16)+(y//16)+t//4)%5==0 else 0)+((seed>>24)&7)-3
            o.append(min(255,max(0,v)))
    return bytes(o)
if __name__=='__main__':
    import subprocess,math
    d=pat(0)+pat(1); open('pat.raw','wb').write(d)
    for a in ["colorlevels=rimin=-1:rimax=-1:gimin=-1:gimax=-1:bimin=-1:bimax=-1","colorlevels=rimin=0.2:gimax=0.8:preserve=max","colorlevels=rimin=0.2:gimax=0.8:preserve=avg"]:
        o=subprocess.run(['ffmpeg','-v','error','-nostdin','-f','rawvideo','-pix_fmt','rgb24','-s','96x64','-i','pat.raw','-vf',a,'-f','rawvideo','-'],capture_output=True).stdout
        n=96*64*3
        def psnr(x,y): 
            m=sum((p-q)**2 for p,q in zip(x,y))/len(x); return 10*math.log10(65025/m) if m else 999
        for f in range(2):
            z=o[f*n:f*n+n]; print(a[:40],f,'zeros %.2f ff %.2f input %.2f noauto'%(psnr(z,bytes(n)),psnr(z,b'\xff'*n),psnr(z,d[f*n:f*n+n])))
