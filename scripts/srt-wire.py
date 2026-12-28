#!/usr/bin/env python3
"""What an SRT sender really sent: reads a capture of one connection.

    sudo tcpdump -i lo -w x.pcap udp port 9000      (while it runs)
    scripts/srt-wire.py x.pcap LISTENER_PORT caller|listener [payload.ts]

The last-but-one argument is the role of the side that sends the data. Prints one line:
packets on the wire (each counted once), holes among them, the time and order of the goodbye
and the last acknowledgement; and writes the payload up to the first hole (unencrypted streams
only). With netem on the interface the capture sees what is left after the losses.
"""
import struct
import sys

raw = open(sys.argv[1], "rb").read()
port, role = int(sys.argv[2]), sys.argv[3]
magic = raw[:4]
end = "<" if magic in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1") else ">"
nano = magic in (b"\x4d\x3c\xb2\xa1", b"\xa1\xb2\x3c\x4d")
link = struct.unpack(end + "I", raw[20:24])[0]
skip = {1: 14, 0: 4, 113: 16, 276: 20}[link & 0xFFFF]
at = 24
data, order, n = {}, [], 0
bye = {}  # who said goodbye first, when, after how many data packets
acked = after = 0
t0 = last = None
while at + 16 <= len(raw):
    s, u, size, _ = struct.unpack(end + "IIII", raw[at : at + 16])
    p = raw[at + 16 + skip : at + 16 + size]
    at += 16 + size
    if len(p) < 44 or p[0] >> 4 != 4 or p[9] != 17:
        continue
    udp = (p[0] & 15) * 4
    src, dst = struct.unpack(">HH", p[udp : udp + 4])
    b = p[udp + 8 :]
    if port not in (src, dst) or len(b) < 16:
        continue
    t = s + u / (1e9 if nano else 1e6)
    t0 = t0 or t
    from_sender = (dst == port) == (role == "caller")
    first = struct.unpack(">I", b[:4])[0]
    if from_sender and first >> 31 == 0:
        data.setdefault(first, b[16:])
        n += 1
        last = t
        after += bool(bye)
    elif first >> 31:
        kind = first >> 16 & 0x7FFF
        if kind == 5:
            bye.setdefault("sender" if from_sender else "receiver", (t, len(data)))
        if kind == 2 and not from_sender and len(b) >= 20:
            acked = struct.unpack(">I", b[16:20])[0]
if not data:
    sys.exit("no data packets in the capture")
seqs = sorted(data)
if seqs[-1] - seqs[0] > 1 << 30:  # wrapped
    seqs.sort(key=lambda x: (x + (1 << 30)) & 0x7FFFFFFF)
want = [(seqs[0] + i) & 0x7FFFFFFF for i in range(((seqs[-1] - seqs[0]) & 0x7FFFFFFF) + 1)]
holes = [i for i, x in enumerate(want) if x not in data]
goodbye = "; ".join(f"goodbye of the {w} {1000 * (t - last):+.0f} ms after the last data" for w, (t, _) in bye.items())
print(
    f"{len(data)} packets on the wire, {len(holes)} missing there {[len(want) - i for i in holes][:8]} from the end; "
    f"{len(want) - ((acked - want[0]) & 0x7FFFFFFF)} not acknowledged; {goodbye or 'no goodbye'}, {after} data packets after it"
)
if len(sys.argv) > 4:
    good = want[: holes[0]] if holes else want
    open(sys.argv[4], "wb").write(b"".join(data[x] for x in good))
