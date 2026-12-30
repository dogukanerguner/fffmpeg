#!/usr/bin/env python3
"""soak.py FFFMPEG PROTOCOL MINUTES [SERVER_RESTART_MINUTES] [WORK_DIR]

Publishes for hours: rtmp, srt, rtsp or whip to MediaMTX in docker, or hls into a directory.
Four programs do it at the same time, fffmpeg and ffmpeg, each once with -c copy and once with
libx264 at 4 Mbit/s, all from one source that has a white flash and a beep every four seconds.
The server is killed and started again every SERVER_RESTART_MINUTES (20); in runs of an hour or more
the first ten times come after two minutes each: until then the heap still finds its size (what is
freed when a session ends lies elsewhere than what the next one needs), and that is not taken for
memory that grows with time. And in the encoded
streams the time stamps run over their 33 or 32 bits when 5/12 of the time are over.

Every half minute the memory and processor time of the programs are read, and now and then each
stream is pulled and the distance between its flashes and beeps is measured. The end is a report;
"FAIL" stands before what is wrong with fffmpeg, and the exit status is always 0."""
import json, os, re, subprocess, sys, time

FF, PROTOCOL, MINUTES = os.path.realpath(sys.argv[1]), sys.argv[2], float(sys.argv[3])
RESTART = float(sys.argv[4]) if len(sys.argv) > 4 else 20
WORK = os.path.realpath(sys.argv[5] if len(sys.argv) > 5 else "soak-" + PROTOCOL)
os.makedirs(WORK, exist_ok=True)
os.chdir(WORK)
TICK = os.sysconf("SC_CLK_TCK")
NAME = "soak-mediamtx"
START = time.monotonic()
# Restarts at the beginning, and the minutes between them.
QUICK = (10, 2) if MINUTES >= 60 and PROTOCOL != "hls" else (0, 0)
WARM = QUICK[0] * QUICK[1] + 5 if QUICK[0] else MINUTES / 4


def minutes():
    return (time.monotonic() - START) / 60


def say(*a):
    print(*a, flush=True)


def make_source():
    """64 s are a whole number of pictures and of packets of AAC and Opus: loops have no seams."""
    flash = "drawbox=c=white:t=fill:enable='lt(mod(t,4),0.0667)'"
    beep = "aevalsrc='0.05*sin(400*t)+0.7*sin(6283*t)*lt(mod(t,4),0.1)':s=48000:d=64,aformat=channel_layouts=stereo"
    bf = "0" if PROTOCOL in ("rtsp", "whip") else "2"
    sound = ["-c:a", "libopus"] if PROTOCOL == "whip" else ["-c:a", "aac"]
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s=1280x720:r=30:d=64,{flash}", "-f", "lavfi", "-i", beep]
        + ["-c:v", "libx264", "-preset", "veryfast", "-b:v", "4M", "-maxrate", "4M", "-bufsize", "8M", "-g", "60", "-bf", bf]
        + sound
        + ["-b:a", "128k", "-frames:a", "3200" if PROTOCOL == "whip" else "3000", "source.mkv"],
        check=True,
    )


def target(name):
    """The output of a program, and where the stream can be had."""
    if PROTOCOL == "rtmp":
        u = f"rtmp://127.0.0.1:1935/live/{name}"
        return ["-f", "flv", u], [u]
    if PROTOCOL == "srt":
        u = "srt://127.0.0.1:8890?streamid="
        return ["-f", "mpegts", f"{u}publish:live/{name}&pkt_size=1316"], [f"{u}read:live/{name}"]
    if PROTOCOL == "rtsp":
        u = f"rtsp://127.0.0.1:8554/live/{name}"
        way = "udp" if name.endswith("copy") else "tcp"
        return ["-rtsp_transport", way, "-f", "rtsp", u], ["-rtsp_transport", "tcp", "-i", u][:2] + [u]
    if PROTOCOL == "whip":
        return ["-f", "whip", f"http://127.0.0.1:8889/live/{name}/whip"], ["-rtsp_transport", "tcp", f"rtsp://127.0.0.1:8554/live/{name}"]
    os.makedirs(name, exist_ok=True)
    o = ["-f", "hls", "-hls_time", "2", "-hls_list_size", "6", "-hls_flags", "delete_segments", f"{name}/live.m3u8"]
    return o, ["-live_start_index", "-4", f"{name}/live.m3u8"]


def run_over():
    """Options with which the time stamps begin anew when 5/12 of the time are over."""
    s = MINUTES * 60 * 5 / 12
    if PROTOCOL == "rtmp":
        return ["-output_ts_offset", f"{2**32 / 1000 - s:.3f}"]
    if PROTOCOL in ("srt", "hls"):
        return ["-output_ts_offset", f"{2**33 / 90000 - s:.3f}"]
    return ["-rtp_timestamp", str(2**32 - int(s * 90000))]


class Program:
    def __init__(self, tool, encode):
        self.ours, self.encode = tool != "ffmpeg", encode
        self.name = ("ours" if self.ours else "ffmpeg") + ("-enc" if encode else "-copy")
        to, self.source = target(self.name)
        c = ["-c", "copy"]
        if encode:
            c = ["-c:v", "libx264", "-preset", "veryfast", "-b:v", "4M", "-maxrate", "4M", "-bufsize", "8M", "-g", "60"]
            # A flash makes libx264 predict with weights, and each of its threads fills a picture's memory (1.1 MB)
            # the first time that happens to it. With 6 threads the flashes, every 120 pictures, would all go to the
            # same one, until sound and picture have drifted apart by a picture after half an hour: that looks
            # like a leak, also in ffmpeg. With 7 all have had one after half a minute.
            c += ["-threads", "7"]
            c += ["-c:a", "libopus" if PROTOCOL == "whip" else "aac", "-b:a", "128k"]
            c += ["-bf", "0"] if PROTOCOL in ("rtsp", "whip") else []
            c += run_over() if self.ours or PROTOCOL not in ("rtsp", "whip") else []
        again = ["-reconnect", "1", "-reconnect_delay_max", "2"] if self.ours and PROTOCOL != "hls" else []
        self.command = [tool, "-nostdin", "-v", "warning", "-re", "-stream_loop", "-1", "-i", "source.mkv"]
        self.command += ["-map", "0:v", "-map", "0:a", *c, *again, *to]
        self.process, self.starts, self.cpu, self.alive, self.before = None, 0, 0.0, 0.0, (0.0, 0.0)
        self.memory, self.mapped, self.drift, self.threads, self.files = [], [], [], 0, 0
        self.start()

    def start(self):
        self.log = open(self.name + ".log", "ab")
        self.process = subprocess.Popen(self.command, stdout=self.log, stderr=self.log, stdin=subprocess.DEVNULL)
        self.starts += 1
        self.before = (0.0, time.monotonic())

    def look(self):
        """Memory (KB), processor time; and a new start for what has ended."""
        if self.process.poll() is not None:
            say(f"{minutes():6.1f} min  {self.name} ended with {self.process.returncode}")
            self.start()
            return
        try:
            stat = open(f"/proc/{self.process.pid}/stat").read().rsplit(")", 1)[1].split()
            status = open(f"/proc/{self.process.pid}/status").read()
            self.files = len(os.listdir(f"/proc/{self.process.pid}/fd"))
        except OSError:
            return
        cpu, now = (int(stat[11]) + int(stat[12])) / TICK, time.monotonic()
        self.cpu += cpu - self.before[0]
        self.alive += now - self.before[1]
        self.before = (cpu, now)
        self.threads = int(re.search(r"Threads:\s+(\d+)", status)[1])
        self.memory.append((minutes(), int(re.search(r"VmRSS:\s+(\d+)", status)[1])))
        # (that of the program itself and its libraries, which is only read from the disk)
        self.mapped.append(int(re.search(r"RssFile:\s+(\d+)", status)[1]))

    def pull(self):
        out = self.name + ".mkv"
        r = subprocess.run(["timeout", "-k", "5", "60", "ffmpeg", "-nostdin", "-y", "-v", "error", *self.source[:-1], "-i", self.source[-1], "-t", "14", "-c", "copy", out], capture_output=True, text=True)
        d = distance(out) if r.returncode == 0 else None
        self.drift.append((minutes(), d))
        return d if d is not None else "nothing: " + " ".join(r.stderr.split())[-200:]


def distance(path):
    """How many ms the beeps come after the flashes; None if there are none."""

    o = subprocess.run(["ffprobe", "-v", "quiet", "-select_streams", "v:0", "-show_entries", "frame=pts_time:format=start_time", "-of", "json", path], capture_output=True, text=True).stdout
    o = json.loads(o or "{}")
    v = [float(f["pts_time"]) for f in o.get("frames", []) if "pts_time" in f]

    def raw(*o):
        return subprocess.run(["ffmpeg", "-nostdin", "-v", "quiet", "-i", path, *o, "-"], capture_output=True).stdout

    if not v:
        return None
    start = float(o["format"]["start_time"])
    pictures = raw("-map", "0:v:0", "-vf", "scale=16:9:flags=area", "-pix_fmt", "gray", "-fps_mode", "passthrough", "-f", "rawvideo")
    bright = [t for i, t in enumerate(v) if len(pictures) >= (i + 1) * 144 and sum(pictures[i * 144 : i * 144 + 144]) > 144 * 210]
    sound = memoryview(raw("-map", "0:a:0", "-af", "aresample=8000:async=1:first_pts=0", "-ac", "1", "-f", "s16le")).cast("h")
    loud = [start + i / 8000 for i in range(0, len(sound) - 40, 40) if max(sound[i : i + 40]) > 8000]
    first = lambda l: [t for i, t in enumerate(l) if i == 0 or t - l[i - 1] > 1]
    flashes, beeps = first(bright), first(loud)
    d = sorted(min((b - f for b in beeps), key=abs) for f in flashes if beeps)
    d = [x for x in d if abs(x) < 2]
    return round(d[len(d) // 2] * 1000) if d else None


def server(start=True):
    if PROTOCOL == "hls":
        return
    if start:
        for _ in range(4):
            if subprocess.run(["docker", "run", "-d", "--name", NAME, "--network", "host", "bluenviron/mediamtx:latest"], stdout=subprocess.DEVNULL).returncode == 0:
                break
            subprocess.run(["docker", "rm", "-f", NAME])
            time.sleep(20)
    else:
        subprocess.run(["docker", "kill", NAME], stdout=subprocess.DEVNULL)
        time.sleep(3)
        subprocess.run(["docker", "start", NAME], stdout=subprocess.DEVNULL)
    time.sleep(5)


def report(programs, whole, restarts):
    say(f"\n== {PROTOCOL}: {minutes():.0f} minutes, {restarts} restarts of the server, distance of beep and flash in the source {whole} ms")
    for p in programs:
        m = [k for _, k in p.memory]
        late = [(t, k) for t, k in p.memory if t > WARM]
        bad = []
        say(f"-- {p.name}: started {p.starts} times, {p.threads} threads, {p.files} open files")
        if m:
            step = max(1, len(m) // 12)
            say("   memory, MB: " + " ".join(f"{k / 1024:.1f}" for k in m[::step]) + f"; highest {max(m) / 1024:.1f}")
        if len(late) > 5 and p.starts == 1:
            x, y = sum(t for t, _ in late) / len(late), sum(k for _, k in late) / len(late)
            slope = sum((t - x) * (k - y) for t, k in late) / sum((t - x) ** 2 for t, _ in late) * 60
            say(f"   memory after {WARM:.0f} minutes: {slope:+.0f} KB in an hour")
            m0, m1 = p.memory[0][1] / 1024, late[0][1] / 1024
            top, steps = late[0][1], []
            for t, m in late:
                if m > top + 200:
                    steps.append(f"{t:.1f}':+{m - top}")
                top = max(top, m)
            say(f"   steps of more than 200 KB after that: {' '.join(steps) or 'none'}")
            say(f"   from the start until then: {m0:.1f} to {m1:.1f} MB; at the end {late[-1][1] / 1024:.1f}; mapped files in that: {p.mapped[0] / 1024:.1f}, {p.mapped[-len(late)] / 1024:.1f}, {p.mapped[-1] / 1024:.1f}")
            half = len(late) // 2
            grown = (sum(k for _, k in late[half:]) / (len(late) - half) - sum(k for _, k in late[:half]) / half) / 1024
            if grown > max(2, y / 1024 * 0.05):
                bad.append(f"memory grows: {grown:.1f} MB from one half to the other")
        say(f"   processor: {100 * p.cpu / max(p.alive, 1):.2f} % of one core ({p.cpu:.0f} s in {p.alive / 60:.0f} min)")
        d = [x for _, x in p.drift if x is not None]
        say("   sound after picture, ms: " + " ".join(f"{t:.0f}':{x if x is not None else '-'}" for t, x in p.drift))
        text = open(p.name + ".log", errors="replace").read()
        if p.ours:
            back = text.count("Recovery successful")
            say(f"   came back {back} times")
            if p.starts > 1:
                bad.append(f"it ended {p.starts - 1} times")
            if PROTOCOL != "hls" and back < restarts:
                bad.append(f"came back {back} times of {restarts}")
            if len(d) < len(p.drift):
                bad.append(f"{len(p.drift) - len(d)} of {len(p.drift)} pulls gave nothing")
            # The source loops, and a loop lasts some ms longer than its pictures. With a constant frame rate that is
            # made up by a picture (33 ms) now and then, and at the seam the measurement is off by up to 23 ms. Into a
            # file, without any server, the distances were spread over 40 ms with fffmpeg and 53 with ffmpeg.
            if d and max(d) - min(d) > (60 if p.encode else 30):
                bad.append(f"the distance of sound and picture is not steady: {min(d)} to {max(d)} ms")
            if PROTOCOL == "hls" and len(os.listdir(p.name)) > 12:
                bad.append(f"{len(os.listdir(p.name))} files are left")
        lines = {}
        for l in text.splitlines():
            l = re.sub(r"0x[0-9a-f]+|\d+", "N", l.split("\r")[-1])[:160]
            lines[l] = lines.get(l, 0) + 1
        for l, n in sorted(lines.items(), key=lambda x: -x[1])[:5]:
            say(f"   log, {n} times: {l}")
        for b in bad:
            say(f"FAIL {p.name}: {b}")
        if p.ours and not bad:
            say(f"ok   {p.name}")


def main():
    make_source()
    whole = distance("source.mkv")
    server()
    # (that of many distributions has no WHIP)
    formats = subprocess.run(["ffmpeg", "-v", "quiet", "-muxers"], capture_output=True, text=True).stdout
    tools = (FF, "ffmpeg") if PROTOCOL != "whip" or " whip " in formats else (FF,)
    programs, restarts = [Program(t, e) for t in tools for e in (False, True)], 0
    # (between two restarts, the first time soon)
    every = min(10, MINUTES / 6, RESTART / 2)
    next_pull, next_restart, next_say = every / 2, QUICK[1] or RESTART, 0
    while minutes() < MINUTES:
        time.sleep(min(30, MINUTES * 60 / 40))
        for p in programs:
            p.look()
        now = minutes()
        if now >= next_restart and now < MINUTES - every / 2:
            next_restart += QUICK[1] if restarts + 1 < QUICK[0] else RESTART
            if PROTOCOL != "hls":
                restarts += 1
                server(False)
        elif now >= next_pull:
            next_pull += every
            say(f"{now:6.1f} min  " + ", ".join(f"{p.name}: {p.memory[-1][1] / 1024 if p.memory else 0:.1f} MB, {p.pull()} ms" for p in programs))
    for p in programs:
        p.look()
    for p in programs:
        p.pull()
    for p in programs:
        p.process.terminate()
    for p in programs:
        try:
            p.process.wait(20)
        except subprocess.TimeoutExpired:
            say(f"{'FAIL ' if p.ours else ''}{p.name} does not end")
            p.process.kill()
    report(programs, whole, restarts)
    if PROTOCOL != "hls":
        open("server.log", "wb").write(subprocess.run(["docker", "logs", NAME], capture_output=True).stdout[-(1 << 20) :])
        subprocess.run(["docker", "rm", "-f", NAME], stdout=subprocess.DEVNULL)


try:
    main()
except Exception as e:
    import traceback

    traceback.print_exc()
    say(f"FAIL the soak itself: {e}")
