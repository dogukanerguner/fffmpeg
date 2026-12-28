#!/usr/bin/env bash
# TEMPORARY. Threads against wall, processor time and memory; what workers wait for. Never fails.
out=${1:-probe-out}; runs=${2:-5}; rep=$out/h264.md; mkdir -p "$out"; root=$(pwd)
clips=$(ls ~/.cache/fffmpeg-bench/*.mp4 ~/.cache/fffmpeg-bench/*/*.mp4 2>/dev/null)
{ echo "## H.264 threads"; lscpu | grep -E 'Model name|Thread|Core|L2|L3'; echo "$clips"; } >"$rep"
python3 - "$runs" $clips >>"$rep" 2>&1 <<'P'
import os,sys,time,subprocess,glob
runs=int(sys.argv[1]); clips=[c for c in sys.argv[2:] if 'crowd' in c or 'rush' in c or 'ducks' in c]
tools={"ffmpeg":"ffmpeg"}
for b in sorted(glob.glob("target/bin-*")):
    n=os.path.basename(b)[4:]
    if n not in("trace","v030"): tools[n]=b
def run(t,c,n,err=subprocess.DEVNULL):
    a=[t,"-nostdin","-v","error","-hwaccel","none"]+(["-threads",str(n)] if n else [])+["-i",c,"-an","-f","null","-"]
    w=time.time(); q=subprocess.Popen(a,stdout=subprocess.DEVNULL,stderr=err); e=q.stderr.read().decode() if q.stderr else ""
    _,st,ru=os.wait4(q.pid,0); q.returncode=st
    return time.time()-w,ru.ru_utime+ru.ru_stime,ru.ru_maxrss/1024,ru.ru_nvcsw,e
print("| clip | tool | threads | wall | CPU | busy | MB | switches |\n|---|---|---|---|---|---|---|---|")
for c in clips:
    J=[(t,n) for t in tools for n in ((0,1) if t=="ffmpeg" else (0,1,4,6,7,8,10))]
    R={j:[] for j in J}
    for i in range(runs):
        for j in J: R[j].append(run(tools[j[0]],c,j[1])[:4])
    for j in J:
        r=min(R[j]); print("| %s | %s | %s | %.3f | %.3f | %.0f%% | %.0f | %d |"%(os.path.basename(c),j[0],j[1] or "auto",r[0],r[1],100*r[1]/r[0]/os.cpu_count(),r[2],r[3]))
    sys.stdout.flush()
if os.path.exists("target/bin-trace"):
    for c in clips:
        for n in (0,6,8):
            print("\n",os.path.basename(c),"threads",n or "auto"); print(run("target/bin-trace",c,n,subprocess.PIPE)[4])
P
cat "$rep"; exit 0
