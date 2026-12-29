#!/usr/bin/env python3
"""A WHIP server in front of GStreamer's webrtcbin (libnice, OpenSSL, libsrtp), for one session.

whip-gst.py PORT PROGRAM OUT.mkv

PROGRAM: whip-gst.c, compiled. Writes what arrives to a file until the session is deleted."""
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

port, program, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
offer, answer = out + ".offer", out + ".answer"
child = None


class Http(BaseHTTPRequestHandler):
    def reply(self, code, body=b"", **head):
        self.send_response(code)
        for k, v in head.items():
            self.send_header(k.replace("_", "-"), v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        global child
        with open(offer, "wb") as f:
            f.write(self.rfile.read(int(self.headers["Content-Length"])))
        child = subprocess.Popen([program, offer, answer, out], stdin=subprocess.PIPE)
        begun = time.time()
        while not os.path.exists(answer) and time.time() - begun < 15 and child.poll() is None:
            time.sleep(0.01)
        if not os.path.exists(answer):
            return self.reply(500)
        with open(answer, "rb") as f:
            self.reply(201, f.read(), Content_Type="application/sdp", Location="/session")

    def do_DELETE(self):
        self.reply(200)
        child.stdin.close()
        threading.Thread(target=http.shutdown).start()

    def log_message(self, *a):
        pass


for f in (offer, answer):
    if os.path.exists(f):
        os.remove(f)
http = HTTPServer(("127.0.0.1", port), Http)
print("ready", flush=True)
http.serve_forever()
sys.exit(child.wait(10))
