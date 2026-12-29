#!/usr/bin/env python3
"""A WHIP server made of aiortc (its own ICE, libsrtp, OpenSSL, libavcodec), for one stream.

whip-server.py PORT [SECONDS] [LOSS]

Takes one session, optionally loses LOSS of 100 RTP packets, and prints what came out of
the decoders as one line of JSON when the session is deleted or closed. Needs aiortc, aiohttp.
"""
import asyncio
import json
import logging
import os
import random
import sys
import time

from aiohttp import web
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError

if os.environ.get("DEBUG"):
    logging.basicConfig(level=logging.DEBUG)
port = int(sys.argv[1])
limit = float(sys.argv[2]) if len(sys.argv) > 2 else 60
loss = float(sys.argv[3]) if len(sys.argv) > 3 else 0
result = {"token": None, "deleted": False, "state": [], "dropped": 0, "nacks": 0, "plis": 0}
peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
over = asyncio.Event()


def media(kind):
    return result.setdefault(kind, {"frames": 0, "first": None, "last": None, "wall": None, "back": 0})


async def consume(track):
    m = media(track.kind)
    while True:
        try:
            f = await track.recv()
        except MediaStreamError:
            return
        t = float(f.pts * f.time_base)
        if m["first"] is None:
            m["first"], m["wall"] = t, time.time()
            m["format"] = [f.width, f.height] if track.kind == "video" else [f.sample_rate, len(f.layout.channels)]
        elif t <= m["last"]:
            m["back"] += 1
        m["frames"] += 1
        m["last"] = t


@peer.on("track")
def on_track(track):
    asyncio.ensure_future(consume(track))


@peer.on("connectionstatechange")
def on_state():
    result["state"].append(peer.connectionState)
    if peer.connectionState in ("closed", "failed"):
        over.set()


def count(receiver, name, key):
    old = getattr(receiver, name)

    async def new(*a):
        result[key] += 1
        await old(*a)

    setattr(receiver, name, new)


async def post(request):
    result["token"] = request.headers.get("Authorization")
    if request.content_type != "application/sdp":
        return web.Response(status=415)
    await peer.setRemoteDescription(RTCSessionDescription(await request.text(), "offer"))
    await peer.setLocalDescription(await peer.createAnswer())
    for t in peer.getTransceivers():
        count(t.receiver, "_send_rtcp_nack", "nacks")
        count(t.receiver, "_send_rtcp_pli", "plis")
        way = t.receiver.transport.transport
        if loss and not hasattr(way, "lossy"):
            way.lossy, old = True, way._recv

            # (in front of the decryption: libsrtp takes no packet a second time)
            async def lossy(old=old):
                while True:
                    data = await old()
                    is_rtp = len(data) > 1 and data[0] >> 6 == 2 and not 192 <= data[1] <= 223
                    if not is_rtp or random.random() * 100 >= loss:
                        return data
                    result["dropped"] += 1

            way._recv = lossy
    head = {"Location": "/session/1"}
    return web.Response(status=201, text=peer.localDescription.sdp, content_type="application/sdp", headers=head)


async def delete(_):
    result["deleted"] = True
    asyncio.get_running_loop().call_later(0.5, over.set)
    return web.Response()


async def main():
    app = web.Application()
    app.add_routes([web.post("/whip", post), web.delete("/session/1", delete)])
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", port).start()
    print("ready", flush=True)
    try:
        await asyncio.wait_for(over.wait(), limit)
    except asyncio.TimeoutError:
        result["timeout"] = True
    await peer.close()
    print(json.dumps(result), flush=True)


asyncio.run(main())
