#!/usr/bin/env python3
"""A small RTSP server for tests: ffmpeg makes the RTP packets, this hands them on.

  rtsp-relay.py FILE [--port N] [--ffmpeg PATH] [--auth basic|digest] [--no-udp]
                [--silent-udp] [--loss PERCENT] [--shuffle] [--no-info] [--bare]
                [--sessions N] [--codecs ARGS]

--no-udp: refuses UDP (461). --silent-udp: accepts it and sends nothing. --loss, --shuffle:
of the UDP datagrams. --no-info: no RTP-Info. --bare: no parameter sets in the description.
User name and password are "user" and "secret".
"""
import argparse, base64, hashlib, os, random, re, select, socket, subprocess, sys, tempfile, time

p = argparse.ArgumentParser()
p.add_argument("file")
p.add_argument("--port", type=int, default=8554)
p.add_argument("--ffmpeg", default="ffmpeg")
p.add_argument("--auth")
p.add_argument("--loss", type=float, default=0)
p.add_argument("--sessions", type=int, default=1)
p.add_argument("--codecs", default="-c copy")
for flag in ("no-udp", "silent-udp", "shuffle", "no-info", "bare"):
    p.add_argument("--" + flag, action="store_true")
a = p.parse_args()


def pair():
    while True:
        s, t = (socket.socket(socket.AF_INET, socket.SOCK_DGRAM) for _ in range(2))
        port = random.randrange(20000, 30000, 2)
        try:
            for n, x in enumerate((s, t)):
                x.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
                x.bind(("127.0.0.1", port + n))
            return port, s, t
        except OSError:
            s.close(), t.close()


def sender(ports, sdp):
    cmd = [a.ffmpeg, "-v", "error", "-nostdin", "-re", "-i", a.file]
    for i, port in enumerate(ports):
        cmd += ["-map", f"0:{'va'[i]}:0", *a.codecs.split()]
        if a.bare and i == 0:
            cmd += ["-bsf:v", "dump_extra"]
        cmd += ["-f", "rtp", f"rtp://127.0.0.1:{port}?pkt_size=1200"]
    return subprocess.Popen(cmd + ["-sdp_file", sdp])


def description():
    """What ffmpeg says about the streams."""
    path = os.path.join(tempfile.mkdtemp(), "x.sdp")
    socks = [pair(), pair()]
    child = sender([s[0] for s in socks], path)
    while not os.path.exists(path) or not os.path.getsize(path):
        time.sleep(0.05)
    time.sleep(0.2)
    child.kill(), child.wait()
    text, n = open(path).read(), 0
    text = text[text.index("v=0"):]
    out = []
    for line in text.splitlines():
        if line.startswith("m="):
            line = re.sub(r"^m=(\w+) \d+", r"m=\1 0", line)
            out += [line, f"a=control:track{n}"]
            n += 1
            continue
        if a.bare:
            line = re.sub(r"; ?sprop-[a-z-]+=[^;]*", "", line)
        out.append(line)
    return "\r\n".join(out) + "\r\n"


def allowed(method, headers):
    if not a.auth:
        return True
    got = headers.get("authorization", "")
    if a.auth == "basic":
        return got == "Basic " + base64.b64encode(b"user:secret").decode()
    f = dict(re.findall(r'(\w+)="?([^",]*)"?', got))
    md5 = lambda t: hashlib.md5(t.encode()).hexdigest()
    want = md5(":".join([md5("user:relay:secret"), "abc123", md5(f"{method}:{f.get('uri')}")]))
    return f.get("response") == want


def serve(c, sdp):
    c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    buf, tracks, child, counts = b"", {}, None, {}
    held = {}
    while True:
        socks = {s: (n, i) for n, t in tracks.items() for i, s in enumerate(t["socks"])} if child else {}
        ready = select.select([c, *socks], [], [], 0.2)[0]
        for s in ready:
            if s is c:
                continue
            n, i = socks[s]
            data, t = s.recv(65536), tracks[n]
            if t["to"] is None:
                c.sendall(b"$" + bytes([n * 2 + i]) + len(data).to_bytes(2, "big") + data)
            elif not a.silent_udp:
                if i == 0 and random.random() * 100 < a.loss:
                    continue
                send = [data]
                if a.shuffle and i == 0:
                    if n not in held and random.random() < 0.1:
                        held[n] = data
                        continue
                    if n in held:
                        send.append(held.pop(n))
                for d in send:
                    t["out"][i].sendto(d, (t["to"][0], t["to"][1] + i))
        if child and child.poll() is not None and not ready:
            time.sleep(0.3)
            print("SENT", flush=True)
            return
        if c not in ready:
            continue
        more = c.recv(65536)
        if not more:
            print("CLIENT CLOSED", flush=True)
            if child:
                child.kill(), child.wait()
            return
        buf += more
        while buf:
            if buf[:1] == b"$":
                if len(buf) < 4 or len(buf) < 4 + int.from_bytes(buf[2:4], "big"):
                    break
                kind = buf[5]
                counts[kind] = counts.get(kind, 0) + 1
                if counts[kind] == 1:
                    print("REPORT", kind, "on channel", buf[1], flush=True)
                buf = buf[4 + int.from_bytes(buf[2:4], "big"):]
                continue
            if b"\r\n\r\n" not in buf:
                break
            head, buf = buf.split(b"\r\n\r\n", 1)
            lines = head.decode().split("\r\n")
            method, uri = lines[0].split()[:2]
            h = {k.strip().lower(): v.strip() for k, v in (l.split(":", 1) for l in lines[1:])}
            print(method, uri, h.get("transport", ""), flush=True)
            status, more, body = "200 OK", [], ""
            if not allowed(method, h) and method != "OPTIONS":
                status = "401 Unauthorized"
                more = ['WWW-Authenticate: Basic realm="relay"'] if a.auth == "basic" else ['WWW-Authenticate: Digest realm="relay", nonce="abc123"']
            elif method == "OPTIONS":
                more = ["Public: OPTIONS, DESCRIBE, SETUP, PLAY, GET_PARAMETER, TEARDOWN"]
            elif method == "DESCRIBE":
                more, body = ["Content-Type: application/sdp", f"Content-Base: {uri}/"], sdp
            elif method == "SETUP":
                n, t = int(uri[-1]), h["transport"]
                if "client_port" in t and a.no_udp:
                    status = "461 Unsupported Transport"
                else:
                    port, *s = pair()
                    tracks[n] = {"port": port, "socks": s, "to": None}
                    if "client_port" in t:
                        their = int(re.search(r"client_port=(\d+)", t)[1])
                        own, *out = pair()
                        tracks[n].update(to=(c.getpeername()[0], their), out=out)
                        t += f";server_port={own}-{own + 1}"
                    more = ["Transport: " + t]
            elif method == "PLAY":
                child = sender([tracks[n]["port"] for n in sorted(tracks)], "/dev/null")
            if method != "OPTIONS" and status[0] == "2":
                more.append("Session: 12345678;timeout=4")
            c.sendall("\r\n".join([f"RTSP/1.0 {status}", f"CSeq: {h.get('cseq')}", *more, f"Content-Length: {len(body)}", "", body]).encode())
            if method == "TEARDOWN":
                if child:
                    child.kill(), child.wait()
                return


sdp = description()
l = socket.create_server(("127.0.0.1", a.port))
print("READY", flush=True)
for _ in range(a.sessions):
    c, _ = l.accept()
    with c:
        serve(c, sdp)
