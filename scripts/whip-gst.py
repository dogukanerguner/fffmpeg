#!/usr/bin/env python3
"""A WHIP server made of GStreamer's webrtcbin (libnice, OpenSSL, libsrtp) for one session.

whip-gst.py PORT OUT.mkv

Writes what arrives (H.264 and Opus) to a file until the session is deleted."""
import faulthandler
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import gi

gi.require_version("Gst", "1.0")
gi.require_version("GstWebRTC", "1.0")
gi.require_version("GstSdp", "1.0")
from gi.repository import GLib, Gst, GstSdp, GstWebRTC  # noqa: E402

Gst.init(None)
faulthandler.enable()
pipe = Gst.parse_launch(f"webrtcbin name=w bundle-policy=max-bundle latency=200 matroskamux name=m ! filesink location={sys.argv[2]}")
peer = pipe.get_by_name("w")
# (what these hold must live as long as the replies that point into them)
promises, gathered = [], threading.Event()
loop = GLib.MainLoop()


def on_pad(_, pad):
    if pad.direction != Gst.PadDirection.SRC:
        return
    name = pad.get_current_caps().get_structure(0).get_string("encoding-name")
    tail = "rtph264depay ! h264parse" if name == "H264" else "rtpopusdepay ! opusparse"
    b = Gst.parse_bin_from_description(f"queue ! {tail}", True)
    pipe.add(b)
    b.link(pipe.get_by_name("m"))
    b.sync_state_with_parent()
    print("pad", name, pad.link(b.get_static_pad("sink")), flush=True)


def on_gathering(w, _):
    if w.get_property("ice-gathering-state") == GstWebRTC.WebRTCICEGatheringState.COMPLETE:
        gathered.set()


def on_message(_, m):
    if m.type == Gst.MessageType.ERROR:
        print("error", m.parse_error(), flush=True)
    if m.type in (Gst.MessageType.ERROR, Gst.MessageType.EOS):
        loop.quit()


peer.connect("pad-added", on_pad)
peer.connect("notify::ice-gathering-state", on_gathering)
peer.connect("notify::connection-state", lambda w, _: print(w.get_property("connection-state").value_nick, flush=True))
pipe.get_bus().add_signal_watch()
pipe.get_bus().connect("message", on_message)


def wait(name, *args):
    p = Gst.Promise.new()
    promises.append(p)
    peer.emit(name, *args, p)
    p.wait()
    return p.get_reply()


class Http(BaseHTTPRequestHandler):
    def reply(self, code, body=b"", **head):
        self.send_response(code)
        for k, v in head.items():
            self.send_header(k.replace("_", "-"), v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        _, sdp = GstSdp.SDPMessage.new_from_text(self.rfile.read(int(self.headers["Content-Length"])).decode())
        pipe.set_state(Gst.State.PLAYING)
        offer = GstWebRTC.WebRTCSessionDescription.new(GstWebRTC.WebRTCSDPType.OFFER, sdp)
        wait("set-remote-description", offer)
        a = wait("create-answer", None).get_value("answer")
        wait("set-local-description", a)
        gathered.wait(10)
        text = peer.get_property("local-description").sdp.as_text()
        print(text, flush=True)
        self.reply(201, text.encode(), Content_Type="application/sdp", Location="/session")

    def do_DELETE(self):
        self.reply(200)
        # what is in the jitter buffer comes first
        GLib.timeout_add(500, lambda: pipe.send_event(Gst.Event.new_eos()) and False)
        GLib.timeout_add(3000, loop.quit)

    def log_message(self, *a):
        pass


threading.Thread(target=HTTPServer(("127.0.0.1", int(sys.argv[1])), Http).serve_forever, daemon=True).start()
print("ready", flush=True)
loop.run()
pipe.set_state(Gst.State.NULL)
