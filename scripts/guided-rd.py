#!/usr/bin/env python3
"""Guided transcoding H.264 -> H.264: what the hints of the source stream are worth.

Each clip (Annex B with access unit delimiters, see the `guided` example of
fffmpeg-h264enc) is decoded and encoded again by the harness, per preset and CRF, once
per variant (`guided=N`, a sum of the stage flags in config.rs; 0 is the encoder alone).
The system ffmpeg measures PSNR and SSIM against the DECODED SOURCE (what the encoder was
given), pictures matched by number. Printed per clip and preset: the points, the BD-rate of
every variant against variant 0 (bits at equal PSNR / equal SSIM), and the processor
time and instruction count ratios. Results are cached in a JSON file, so a run can be
continued or extended. With --size WxH the harness scales the pictures down before it encodes
them, and what is compared is that (`dec` then includes the scaling).

usage: guided-rd.py OUT.json --clips a.h264:FPS[:FRAMES] ... --presets veryfast medium
                    --crfs 20 24 28 32 --variants 0 1 3 ... [--jobs N] [--size WxH]
                    [--report-only]

environment:
  HARNESS  path of the harness (default: target/release/examples/guided)

Time: user + system seconds and instructions retired of the whole harness run (decoding
included) as /usr/bin/time -l reports them; `dec` is the same with enc=0. Instruction
counts hardly depend on what else the machine does; seconds do.
"""
import argparse
import concurrent.futures as cf
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location('rd', ROOT + '/scripts/h264enc-rd.py')
rd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rd)
os.rmdir(rd.TMP)
HARNESS = os.environ.get('HARNESS', ROOT + '/target/release/examples/guided')
TMP = tempfile.mkdtemp(prefix='guided-rd-')
LOCK = threading.Lock()
SIZE = ''


def timed(cmd):
    r = subprocess.run('/usr/bin/time -l ' + cmd, shell=True, capture_output=True, text=True)
    u = re.search(r'([\d.]+) user\s+([\d.]+) sys', r.stderr)
    i = re.search(r'(\d+)\s+instructions retired', r.stderr)
    c = re.search(r'(\d+)\s+cycles elapsed', r.stderr)
    cpu = float(u.group(1)) + float(u.group(2)) if u else float('nan')
    return r, cpu, int(i.group(1)) if i else 0, int(c.group(1)) if c else 0


def quality(crf):
    """A point `b2000` is a bitrate target in kbit/s, everything else a CRF."""
    return f'b={crf[1:]}000' if crf.startswith('b') else f'crf={crf}'


def measure(clip, fps, frames, preset, crf, variant, extra):
    tag = f'{os.path.basename(clip)}_{preset}_{crf}_{variant}'.replace('/', '_')
    out = f'{TMP}/{tag}.h264'
    n = f'frames={frames}' if frames else ''
    ref = f'-i {clip}'
    if SIZE:
        n += f' size={SIZE}'
        ref = f'-f rawvideo -pix_fmt yuv420p -s {SIZE} -i {TMP}/{os.path.basename(clip)}.yuv'
    if variant == 'dec':
        r, cpu, ins, cyc = timed(f'{HARNESS} {clip} {fps} {out} enc=0 {n}')
        return {'cpu': cpu, 'ins': ins, 'cyc': cyc}
    r, cpu, ins, cyc = timed(f'{HARNESS} {clip} {fps} {out} preset={preset} {quality(crf)} threads=1 guided={variant} {extra} {n}')
    m = re.search(r'frames=(\d+) hinted=(\d+) bytes=(\d+)', r.stdout)
    if r.returncode != 0 or not m:
        sys.stderr.write(f'FAILED {tag}: {r.stdout[-300:]} {r.stderr[-300:]}\n')
        return None
    nf, hinted, size = int(m.group(1)), int(m.group(2)), int(m.group(3))
    num, _, den = fps.partition('/')
    kbps = size * 8 / 1000 / (nf / (float(num) / float(den or 1)))
    # The source is cut to the pictures that were coded: past the end of the shorter input
    # the filters go on comparing with its last picture.
    q = subprocess.run(
        f'ffmpeg -nostdin -nostats -r {fps} -i {out} -r {fps} {ref} -lavfi '
        f'"[0:v]setpts=N/FR/TB,split[a][c];[1:v]trim=end_frame={nf},setpts=N/FR/TB,split[b][d];'
        f'[a][b]psnr;[c][d]ssim" -f null -',
        shell=True, capture_output=True, text=True)
    md5 = subprocess.run(f'md5 -q {out}', shell=True, capture_output=True, text=True).stdout.strip()
    os.remove(out)
    p = re.search(r'PSNR y:([\d.inf]+) u:[\d.inf]+ v:[\d.inf]+ average:([\d.inf]+)', q.stderr)
    s = re.search(r'SSIM .*All:[\d.]+ \(([\d.inf]+)\)', q.stderr)
    if not p or not s:
        sys.stderr.write(f'no metrics for {tag}: {q.stderr[-300:]}\n')
        return None
    return {'kbps': kbps, 'psnr': float(p.group(2)), 'psnr_y': float(p.group(1)), 'ssim': float(s.group(1)),
            'cpu': cpu, 'ins': ins, 'cyc': cyc, 'frames': nf, 'hinted': hinted, 'md5': md5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--clips', nargs='+', default=[])
    ap.add_argument('--presets', nargs='+', default=['veryfast', 'medium', 'slow'])
    ap.add_argument('--crfs', nargs='+', default=['20', '24', '28', '32'])
    ap.add_argument('--variants', nargs='+', default=['0', '1'])
    ap.add_argument('--extra', default='')
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--report-only', action='store_true')
    ap.add_argument('--size', default='')
    a = ap.parse_args()
    global SIZE
    SIZE = a.size
    db = json.load(open(a.out)) if os.path.exists(a.out) else {}
    clips = [(c.split(':') + [''])[:3] for c in a.clips]
    todo = []
    for clip, fps, frames in clips:
        name = os.path.basename(clip)
        if f'{name}|dec' not in db:
            todo.append((f'{name}|dec', (clip, fps, frames, '', '', 'dec', '')))
        for preset in a.presets:
            for crf in a.crfs:
                for v in a.variants:
                    key = f'{name}|{preset}|{crf}|{v}'
                    if key not in db:
                        todo.append((key, (clip, fps, frames, preset, crf, v, a.extra)))
    if SIZE and todo and not a.report_only:
        for clip, fps, frames in clips:
            # The pictures the encoder is given, to compare with.
            lim = f'frames={frames}' if frames else ''
            subprocess.run(f'{HARNESS} {clip} {fps} /dev/null enc=0 size={SIZE} {lim} raw={TMP}/{os.path.basename(clip)}.yuv',
                           shell=True, check=True, capture_output=True)
    if not a.report_only:
        def work(item):
            key, args = item
            r = measure(*args)
            with LOCK:
                if r:
                    db[key] = r
                    json.dump(db, open(a.out, 'w'), indent=0)
        with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
            list(ex.map(work, todo))
    report(db, [os.path.basename(c[0]) for c in clips], a.presets, a.crfs, a.variants)
    shutil.rmtree(TMP, ignore_errors=True)


def report(db, names, presets, crfs, variants):
    base = variants[0]
    summary = {}
    for preset in presets:
        print(f'=== preset {preset}')
        for name in names:
            pts = {v: [db.get(f'{name}|{preset}|{c}|{v}') for c in crfs] for v in variants}
            if any(p is None for v in variants for p in pts[v]):
                print(f'  {name}: incomplete')
                continue
            dec = db.get(f'{name}|dec', {'cpu': 0, 'ins': 0})
            tup = lambda p: (p['kbps'], p['psnr'], p['psnr_y'], p['ssim'])
            ref = [tup(p) for p in pts[base]]
            print(f'  {name}  (decode alone: {dec["cpu"]:.2f} s, {dec["ins"] / 1e9:.2f} G instructions)')
            for v in variants:
                t = [tup(p) for p in pts[v]]
                cpu = sum(p['cpu'] for p in pts[v])
                ins = sum(p['ins'] for p in pts[v])
                cpu0 = sum(p['cpu'] for p in pts[base])
                ins0 = sum(p['ins'] for p in pts[base])
                n = len(crfs)
                line = (f'    g={v:>3}: ' + ' '.join(f'{p["kbps"]:8.0f}k {p["psnr"]:5.2f} {p["ssim"]:5.2f}' for p in pts[v])
                        + f' | cpu {cpu:6.2f}s ins {ins / 1e9:7.2f}G')
                if v != base:
                    bp, bs = rd.bd_rate(ref, t, 1), rd.bd_rate(ref, t, 3)
                    r_cpu, r_ins = cpu / cpu0, ins / ins0
                    # The encoder alone: the decoder's part taken off.
                    e_ins = (ins - n * dec['ins']) / max(1, ins0 - n * dec['ins'])
                    line += f' | BD psnr {bp:+6.2f}% ssim {bs:+6.2f}% | cpu x{r_cpu:.3f} ins x{r_ins:.3f} (encoder x{e_ins:.3f})'
                    summary.setdefault((preset, v), []).append((name, bp, bs, r_cpu, r_ins, e_ins))
                print(line)
    print('=== summary: mean over clips (worst clip); BD-rate against the first variant, negative = fewer bits')
    print(f'{"preset":9s} {"guided":>6s} {"BD psnr":>18s} {"BD ssim":>18s} {"cpu":>7s} {"ins":>7s} {"enc ins":>8s}')
    for (preset, v), rows in summary.items():
        m = lambda k: sum(r[k] for r in rows) / len(rows)
        gm = lambda k: math.exp(sum(math.log(r[k]) for r in rows) / len(rows))
        wp = max(rows, key=lambda r: r[1])
        ws = max(rows, key=lambda r: r[2])
        print(f'{preset:9s} {v:>6s} {m(1):+6.2f}% ({wp[1]:+5.2f}% {wp[0][:8]:8s}) {m(2):+6.2f}% ({ws[2]:+5.2f}% {ws[0][:8]:8s})'
              f' x{gm(3):.3f} x{gm(4):.3f} x{gm(5):.3f}   [{len(rows)} clips]')


if __name__ == '__main__':
    main()
