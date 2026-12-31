#!/usr/bin/env python3
"""What a user sees of guided transcoding: whole command lines, several repetitions.

For every clip, alternating between the tools, REPS times:
  fffmpeg -i in.mp4 -c:v libfffh264 -preset P -crf Q [-guided N] -c:a copy out.mp4
  ffmpeg  -i in.mp4 -c:v libx264    -preset P -crf Q -c:a copy out.mp4
and prints per tool the best and the median of the processor time (user + system) and of
the wall clock time, the instructions retired (best), the size, and PSNR / SSIM against
the decoded source (pictures matched by number). The load average is printed with it: on
a busy machine the wall clock says little.

usage: guided-e2e.py [--preset medium] [--crf 23] [--reps 5] [--guided 1623 ...]
                     [--threads N] [--fffmpeg PATH] clip.mp4 ...
"""
import argparse
import os
import re
import statistics
import subprocess
import tempfile


def timed(cmd):
    r = subprocess.run('/usr/bin/time -l ' + cmd, shell=True, capture_output=True, text=True)
    u = re.search(r'([\d.]+) real\s+([\d.]+) user\s+([\d.]+) sys', r.stderr)
    i = re.search(r'(\d+)\s+instructions retired', r.stderr)
    if r.returncode != 0 or not u:
        raise SystemExit(f'failed: {cmd}\n{r.stderr[-500:]}')
    return float(u.group(1)), float(u.group(2)) + float(u.group(3)), int(i.group(1)) if i else 0


def quality(out, src):
    q = subprocess.run(
        f'ffmpeg -nostdin -nostats -i {out} -i {src} -lavfi '
        f'"[0:v]setpts=N/FR/TB,split[a][c];[1:v]setpts=N/FR/TB,split[b][d];[a][b]psnr;[c][d]ssim" -f null -',
        shell=True, capture_output=True, text=True)
    p = re.search(r'PSNR y:([\d.inf]+) u:[\d.inf]+ v:[\d.inf]+ average:([\d.inf]+)', q.stderr)
    s = re.search(r'SSIM .*All:([\d.]+) \(([\d.inf]+)\)', q.stderr)
    return float(p.group(2)), float(s.group(2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('clips', nargs='+')
    ap.add_argument('--preset', default='medium')
    ap.add_argument('--crf', default='23')
    ap.add_argument('--reps', type=int, default=5)
    ap.add_argument('--guided', nargs='+', default=['1623'])
    ap.add_argument('--threads', default='')
    ap.add_argument('--fffmpeg', default='target/release/fffmpeg')
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix='guided-e2e-')
    th = f'-threads {a.threads}' if a.threads else ''
    for clip in a.clips:
        tools = [('fffmpeg unguided', f'{a.fffmpeg} -nostdin -v error -y {th} -i {clip} -c:v libfffh264 -preset {a.preset} -crf {a.crf} {th} -c:a copy')]
        for g in a.guided:
            tools.append((f'fffmpeg -guided {g}', tools[0][1] + f' -guided {g}'))
        tools.append(('ffmpeg libx264', f'ffmpeg -nostdin -v error -y {th} -i {clip} -c:v libx264 -preset {a.preset} -crf {a.crf} {th} -c:a copy'))
        runs = {name: [] for name, _ in tools}
        loads = []
        for rep in range(a.reps):
            for k, (name, cmd) in enumerate(tools):
                loads.append(os.getloadavg()[0])
                runs[name].append(timed(f'{cmd} {tmp}/{k}.mp4'))
        print(f'== {os.path.basename(clip)}: preset {a.preset}, crf {a.crf}, threads {a.threads or "default"}, {a.reps} repetitions, '
              f'load average {min(loads):.0f} to {max(loads):.0f}')
        base = None
        for k, (name, _) in enumerate(tools):
            wall = [r[0] for r in runs[name]]
            cpu = [r[1] for r in runs[name]]
            ins = min(r[2] for r in runs[name])
            size = os.path.getsize(f'{tmp}/{k}.mp4')
            psnr, ssim = quality(f'{tmp}/{k}.mp4', clip)
            base = base or (min(cpu), statistics.median(cpu), ins, size)
            print(f'  {name:20s} cpu best {min(cpu):7.2f} s median {statistics.median(cpu):7.2f} s (x{min(cpu) / base[0]:.3f} / x{statistics.median(cpu) / base[1]:.3f})'
                  f' | wall best {min(wall):6.2f} s median {statistics.median(wall):6.2f} s | {ins / 1e9:7.1f} G ins (x{ins / base[2]:.3f})'
                  f' | {size:9d} bytes (x{size / base[3]:.3f}) | PSNR {psnr:.2f} dB SSIM {ssim:.2f} dB')
            os.remove(f'{tmp}/{k}.mp4')
    os.rmdir(tmp)


if __name__ == '__main__':
    main()
