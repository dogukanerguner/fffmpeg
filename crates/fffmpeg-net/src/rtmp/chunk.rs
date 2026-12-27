//! The RTMP chunk stream: messages cut into chunks, several of them interleaved, with
//! headers that leave out what did not change. Both directions work on memory only; the
//! sockets are elsewhere.
use std::collections::HashMap;
use std::io;

/// Message type ids.
pub mod kind {
    pub const SET_CHUNK_SIZE: u8 = 1;
    pub const ABORT: u8 = 2;
    pub const ACK: u8 = 3;
    pub const USER_CONTROL: u8 = 4;
    pub const WINDOW_ACK_SIZE: u8 = 5;
    pub const SET_PEER_BANDWIDTH: u8 = 6;
    pub const AUDIO: u8 = 8;
    pub const VIDEO: u8 = 9;
    /// Data and commands in AMF3 "envelopes" (one byte, then AMF0).
    pub const DATA_AMF3: u8 = 15;
    pub const COMMAND_AMF3: u8 = 17;
    pub const DATA: u8 = 18;
    pub const COMMAND: u8 = 20;
    pub const AGGREGATE: u8 = 22;
}

/// The chunk size both sides start with.
pub const DEFAULT_CHUNK_SIZE: usize = 128;
/// A message length has 24 bits, so a larger chunk size means nothing.
const MAX_CHUNK_SIZE: usize = 0xff_ffff;
/// Timestamps from here on go to the extended field.
const EXTENDED: u32 = 0xff_ffff;
/// Memory for messages that have begun and not ended, over all chunk streams.
const MAX_PARTIAL: usize = 64 << 20;

#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    pub kind: u8,
    /// Milliseconds, modulo 2^32.
    pub ts: u32,
    /// Message stream id.
    pub stream: u32,
    pub body: Vec<u8>,
}

fn invalid(what: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("RTMP: {}", what.into()))
}

/// Receiving state of one chunk stream.
#[derive(Default)]
struct InStream {
    /// Timestamp of the current (or last) message.
    ts: u32,
    /// The last timestamp field: absolute after a type 0 header, a difference otherwise.
    field: u32,
    extended: bool,
    len: usize,
    kind: u8,
    stream: u32,
    body: Vec<u8>,
    /// A message has begun and is not complete.
    open: bool,
}

/// Puts messages back together from the bytes of the connection.
pub struct ChunkReader {
    streams: HashMap<u32, InStream>,
    chunk_size: usize,
    /// The chunk being read: its chunk stream, and payload bytes still missing.
    current: Option<(u32, usize)>,
    partial: usize,
}

impl Default for ChunkReader {
    fn default() -> Self {
        ChunkReader::new()
    }
}

fn be24(b: &[u8]) -> u32 {
    (b[0] as u32) << 16 | (b[1] as u32) << 8 | b[2] as u32
}

fn be32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

impl ChunkReader {
    pub fn new() -> ChunkReader {
        ChunkReader { streams: HashMap::new(), chunk_size: DEFAULT_CHUNK_SIZE, current: None, partial: 0 }
    }

    pub fn chunk_size(&self) -> usize {
        self.chunk_size
    }

    /// Take bytes from the front of `data`, up to the end of one message at most. Returns
    /// how many were used, and the message if it is complete. No message and bytes left
    /// over means that a chunk header is cut off: call again with those and more.
    ///
    /// Changes of the chunk size and aborted messages are applied here (the message is
    /// still returned).
    pub fn read(&mut self, data: &[u8]) -> io::Result<(usize, Option<Message>)> {
        let mut pos = 0;
        loop {
            let (csid, left) = match self.current {
                Some(c) => c,
                None => match self.header(&data[pos..])? {
                    Some((n, csid)) => {
                        pos += n;
                        let s = self.streams.entry(csid).or_default();
                        (csid, self.chunk_size.min(s.len - s.body.len()))
                    }
                    None => return Ok((pos, None)),
                },
            };
            let s = self.streams.entry(csid).or_default();
            let n = left.min(data.len() - pos);
            s.body.extend_from_slice(&data[pos..pos + n]);
            pos += n;
            if n < left {
                self.current = Some((csid, left - n));
                return Ok((pos, None));
            }
            self.current = None;
            if s.body.len() == s.len {
                s.open = false;
                self.partial = self.partial.saturating_sub(s.len);
                let m = Message { kind: s.kind, ts: s.ts, stream: s.stream, body: std::mem::take(&mut s.body) };
                self.apply(&m)?;
                return Ok((pos, Some(m)));
            }
        }
    }

    fn apply(&mut self, m: &Message) -> io::Result<()> {
        match m.kind {
            kind::SET_CHUNK_SIZE if m.body.len() >= 4 => {
                let n = (be32(&m.body) & 0x7fff_ffff) as usize;
                if n == 0 {
                    return Err(invalid("chunk size 0"));
                }
                self.chunk_size = n.min(MAX_CHUNK_SIZE);
            }
            kind::ABORT if m.body.len() >= 4 => {
                if let Some(s) = self.streams.get_mut(&be32(&m.body)) {
                    if s.open {
                        self.partial = self.partial.saturating_sub(s.len);
                    }
                    s.open = false;
                    s.body = Vec::new();
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Read one chunk header. `None`: not all of it is there. Otherwise its length and the
    /// chunk stream, whose state is ready for the payload.
    fn header(&mut self, d: &[u8]) -> io::Result<Option<(usize, u32)>> {
        let Some(&b0) = d.first() else { return Ok(None) };
        let fmt = b0 >> 6;
        let (csid, mut n) = match b0 & 63 {
            0 if d.len() < 2 => return Ok(None),
            0 => (64 + d[1] as u32, 2),
            1 if d.len() < 3 => return Ok(None),
            1 => (64 + d[1] as u32 + ((d[2] as u32) << 8), 3),
            id => (id as u32, 1),
        };
        let fields = [11, 7, 3, 0][fmt as usize];
        if d.len() < n + fields {
            return Ok(None);
        }
        let h = &d[n..n + fields];
        n += fields;

        let known = self.streams.get(&csid);
        if fmt == 3 && known.is_none() {
            return Err(invalid(format!("a chunk continues stream {csid}, which has not begun")));
        }
        let begins = fmt != 3 || known.is_some_and(|s| !s.open);
        let ts_field = if fmt == 3 { None } else { Some(be24(h)) };
        let extended = ts_field.map_or(known.is_some_and(|s| s.extended), |f| f == EXTENDED);
        let mut field = ts_field.or(known.map(|s| s.field)).unwrap_or(0);
        if extended {
            let Some(e) = d.get(n..n + 4).map(be32) else { return Ok(None) };
            // The extended timestamp is repeated in every chunk of the message, but some
            // senders leave it out behind the first: then these four bytes are payload.
            if begins || known.is_some_and(|s| e == s.field || e == s.ts) {
                n += 4;
                if begins {
                    field = e;
                }
            }
        }
        let s = self.streams.entry(csid).or_default();
        if !begins {
            return Ok(Some((n, csid)));
        }
        if s.open {
            // A new message where the old one should go on: that one is lost.
            self.partial = self.partial.saturating_sub(s.len);
        }
        if fmt <= 1 {
            s.len = be24(&h[3..]) as usize;
            s.kind = h[6];
        }
        if fmt == 0 {
            s.stream = u32::from_le_bytes([h[7], h[8], h[9], h[10]]);
            s.ts = field;
        } else {
            s.ts = s.ts.wrapping_add(field);
        }
        s.field = field;
        s.extended = extended;
        s.open = true;
        self.partial += s.len;
        if self.partial > MAX_PARTIAL {
            return Err(invalid("too much unfinished data"));
        }
        s.body = Vec::with_capacity(s.len.min(4 << 20));
        Ok(Some((n, csid)))
    }
}

/// Sending state of one chunk stream.
#[derive(Clone, Copy, Default)]
struct OutStream {
    used: bool,
    ts: u32,
    stream: u32,
}

/// Chunk stream ids used for sending. All of them fit the one-byte form.
pub mod csid {
    pub const CONTROL: u8 = 2;
    pub const COMMAND: u8 = 3;
    pub const AUDIO: u8 = 4;
    pub const DATA: u8 = 5;
    pub const VIDEO: u8 = 6;
    pub const STREAM_COMMAND: u8 = 8;
}

/// Cuts messages into chunks.
pub struct ChunkWriter {
    chunk_size: usize,
    streams: [OutStream; 64],
}

impl Default for ChunkWriter {
    fn default() -> Self {
        ChunkWriter::new()
    }
}

impl ChunkWriter {
    pub fn new() -> ChunkWriter {
        ChunkWriter { chunk_size: DEFAULT_CHUNK_SIZE, streams: [OutStream::default(); 64] }
    }

    /// Takes effect with the next message. The peer has to be told first.
    pub fn set_chunk_size(&mut self, n: usize) {
        self.chunk_size = n.clamp(1, MAX_CHUNK_SIZE);
    }

    /// Append a message to `out`. `csid` is 2..=63.
    ///
    /// Two header forms are enough: the full one, and the one with a timestamp difference
    /// that leaves out the message stream id.
    pub fn write(&mut self, out: &mut Vec<u8>, csid: u8, kind: u8, ts: u32, stream: u32, body: &[u8]) {
        let len = body.len().min(MAX_CHUNK_SIZE);
        let body = &body[..len];
        let s = &mut self.streams[(csid & 63) as usize];
        let delta = ts.wrapping_sub(s.ts);
        // Time going back cannot be written as a difference.
        let full = !s.used || s.stream != stream || delta >= 1 << 31;
        *s = OutStream { used: true, ts, stream };
        let field = if full { ts } else { delta };
        let extended = field >= EXTENDED;
        out.reserve(len + (len / self.chunk_size + 1) * 5 + 16);
        out.push(if full { csid } else { 0x40 | csid });
        out.extend_from_slice(&field.min(EXTENDED).to_be_bytes()[1..]);
        out.extend_from_slice(&(len as u32).to_be_bytes()[1..]);
        out.push(kind);
        if full {
            out.extend_from_slice(&stream.to_le_bytes());
        }
        if extended {
            out.extend_from_slice(&field.to_be_bytes());
        }
        for (i, part) in body.chunks(self.chunk_size).enumerate() {
            if i > 0 {
                out.push(0xc0 | csid);
                if extended {
                    out.extend_from_slice(&field.to_be_bytes());
                }
            }
            out.extend_from_slice(part);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rtmp::testutil::Rng;

    /// Everything in `data`, delivered `step` bytes at a time.
    fn read_all(r: &mut ChunkReader, data: &[u8], step: usize) -> io::Result<Vec<Message>> {
        let (mut buf, mut out) = (Vec::new(), Vec::new());
        for part in data.chunks(step) {
            buf.extend_from_slice(part);
            loop {
                let (n, m) = r.read(&buf)?;
                buf.drain(..n);
                match m {
                    Some(m) => out.push(m),
                    None => break,
                }
            }
        }
        assert!(buf.len() < 18, "{} bytes not taken", buf.len());
        Ok(out)
    }

    fn body(n: usize, seed: u8) -> Vec<u8> {
        (0..n).map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed)).collect()
    }

    #[test]
    fn writer_and_reader_agree() {
        let sizes = [0usize, 1, 127, 128, 129, 256, 4096, 5000, 100_000];
        for chunk in [1usize, 128, 4096, 65536] {
            let mut w = ChunkWriter::new();
            let mut out = Vec::new();
            let mut sent = Vec::new();
            w.write(&mut out, csid::CONTROL, kind::SET_CHUNK_SIZE, 0, 0, &(chunk as u32).to_be_bytes());
            w.set_chunk_size(chunk);
            // small, 24-bit limit, extended, wrap-around and going back
            let times = [0u32, 40, 0xff_fffe, 0xff_ffff, 0x100_0000, 0x7000_0000, 0xf000_0000, 5, 3, 3];
            for (i, ts) in times.iter().enumerate() {
                let n = if chunk == 1 { sizes[i % 6] } else { sizes[i % sizes.len()] };
                for (cs, k) in [(csid::AUDIO, kind::AUDIO), (csid::VIDEO, kind::VIDEO)] {
                    let m = Message { kind: k, ts: *ts, stream: 1, body: body(n, i as u8) };
                    w.write(&mut out, cs, k, m.ts, 1, &m.body);
                    sent.push(m);
                }
            }
            for step in [1usize, 7, 1000, usize::MAX] {
                let mut r = ChunkReader::new();
                let got = read_all(&mut r, &out, step.min(out.len())).unwrap();
                assert_eq!(r.chunk_size(), chunk);
                assert_eq!(got[1..], sent[..], "chunk size {chunk}, step {step}");
                assert_eq!(r.partial, 0);
            }
        }
    }

    #[test]
    fn all_header_forms() {
        let mut d = Vec::new();
        // type 0: ts 1000, length 3, audio, stream 1
        d.extend_from_slice(&[0x04, 0, 0x03, 0xe8, 0, 0, 3, 8, 1, 0, 0, 0, 1, 2, 3]);
        // type 1: +20, length 2
        d.extend_from_slice(&[0x44, 0, 0, 20, 0, 0, 2, 9, 4, 5]);
        // type 2: +30
        d.extend_from_slice(&[0x84, 0, 0, 30, 6, 7]);
        // type 3: a new message, the same difference
        d.extend_from_slice(&[0xc4, 8, 9]);
        // two- and three-byte chunk stream ids
        d.extend_from_slice(&[0x00, 6, 0, 0, 1, 0, 0, 1, 8, 1, 0, 0, 0, 0xaa]);
        d.extend_from_slice(&[0x01, 6, 1, 0, 0, 2, 0, 0, 1, 8, 1, 0, 0, 0, 0xbb]);
        let got = read_all(&mut ChunkReader::new(), &d, 1).unwrap();
        let m = |kind, ts, b: &[u8]| Message { kind, ts, stream: 1, body: b.to_vec() };
        assert_eq!(
            got,
            [
                m(8, 1000, &[1, 2, 3]),
                m(9, 1020, &[4, 5]),
                m(9, 1050, &[6, 7]),
                m(9, 1080, &[8, 9]),
                m(8, 1, &[0xaa]),
                m(8, 2, &[0xbb]),
            ]
        );
        // a type 3 header directly behind a type 0 one adds that timestamp again
        let d = [0x05, 0, 0, 10, 0, 0, 1, 8, 1, 0, 0, 0, 1, 0xc5, 2];
        let got = read_all(&mut ChunkReader::new(), &d, 100).unwrap();
        assert_eq!((got[0].ts, got[1].ts), (10, 20));
        assert!(ChunkReader::new().read(&[0xc7, 0]).is_err());
    }

    #[test]
    fn interleaved_streams() {
        let (a, v) = (body(300, 1), body(400, 2));
        let mut d = Vec::new();
        d.extend_from_slice(&[0x04, 0, 0, 1, 0, 1, 44, 8, 1, 0, 0, 0]);
        d.extend_from_slice(&a[..128]);
        d.extend_from_slice(&[0x06, 0, 0, 2, 0, 1, 144, 9, 1, 0, 0, 0]);
        d.extend_from_slice(&v[..128]);
        d.push(0xc4);
        d.extend_from_slice(&a[128..256]);
        d.push(0xc6);
        d.extend_from_slice(&v[128..256]);
        // the chunk size changes in the middle of both messages
        d.extend_from_slice(&[0x02, 0, 0, 0, 0, 0, 4, 1, 0, 0, 0, 0, 0, 0, 0, 200]);
        d.push(0xc6);
        d.extend_from_slice(&v[256..400]);
        d.push(0xc4);
        d.extend_from_slice(&a[256..]);
        for step in [1, 50, 5000] {
            let got = read_all(&mut ChunkReader::new(), &d, step).unwrap();
            assert_eq!(got.len(), 3);
            assert_eq!((got[1].kind, &got[1].body), (9, &v));
            assert_eq!((got[2].kind, &got[2].body), (8, &a));
        }
    }

    #[test]
    fn extended_timestamps() {
        let data = body(300, 3);
        let ts = 0x0123_4567u32;
        for repeated in [true, false] {
            let mut d = vec![0x06, 0xff, 0xff, 0xff, 0, 1, 44, 9, 1, 0, 0, 0];
            d.extend_from_slice(&ts.to_be_bytes());
            d.extend_from_slice(&data[..128]);
            for part in [&data[128..256], &data[256..]] {
                d.push(0xc6);
                if repeated {
                    d.extend_from_slice(&ts.to_be_bytes());
                }
                d.extend_from_slice(part);
            }
            // then a small difference: no extended field any more
            d.extend_from_slice(&[0x46, 0, 0, 40, 0, 0, 1, 9, 7]);
            let got = read_all(&mut ChunkReader::new(), &d, 13).unwrap();
            assert_eq!((got[0].ts, &got[0].body), (ts, &data), "repeated: {repeated}");
            assert_eq!((got[1].ts, &got[1].body[..]), (ts + 40, &[7u8][..]));
        }
        // What the writer produces, to the byte.
        let mut w = ChunkWriter::new();
        let mut out = Vec::new();
        w.write(&mut out, 6, 9, ts, 1, &data[..130]);
        assert_eq!(out[..12], [0x06, 0xff, 0xff, 0xff, 0, 0, 130, 9, 1, 0, 0, 0]);
        assert_eq!(out[12..16], ts.to_be_bytes());
        assert_eq!(out[16 + 128], 0xc6);
        assert_eq!(out[16 + 129..16 + 133], ts.to_be_bytes());
        assert_eq!(out.len(), 16 + 130 + 5);
        out.clear();
        w.write(&mut out, 6, 9, ts + 33, 1, &[1]);
        assert_eq!(out, [0x46, 0, 0, 33, 0, 0, 1, 9, 1]);
    }

    #[test]
    fn aborted_message() {
        let mut d = vec![0x04, 0, 0, 1, 0, 1, 44, 8, 1, 0, 0, 0];
        d.extend_from_slice(&[9; 128]);
        d.extend_from_slice(&[0x02, 0, 0, 0, 0, 0, 4, 2, 0, 0, 0, 0, 0, 0, 0, 4]);
        d.extend_from_slice(&[0x04, 0, 0, 5, 0, 0, 1, 8, 1, 0, 0, 0, 1]);
        let mut r = ChunkReader::new();
        let got = read_all(&mut r, &d, 1000).unwrap();
        assert_eq!(got.len(), 2);
        assert_eq!((got[1].ts, &got[1].body[..]), (5, &[1u8][..]));
        assert_eq!(r.partial, 0);
    }

    #[test]
    fn malformed_input_never_panics() {
        // a valid stream with random damage, and plain noise
        let mut w = ChunkWriter::new();
        let mut good = Vec::new();
        for i in 0..30u32 {
            w.write(&mut good, 4 + (i % 3) as u8, 8, i * 0x90_0000, 1, &body(i as usize * 20, i as u8));
        }
        let mut rng = Rng(99);
        for round in 0..5_000 {
            let d: Vec<u8> = if round % 2 == 0 {
                let mut d = good.clone();
                for _ in 0..1 + rng.next() % 8 {
                    let i = rng.next() as usize % d.len();
                    d[i] = rng.next() as u8;
                }
                d
            } else {
                (0..rng.next() % 600).map(|_| rng.next() as u8).collect()
            };
            let mut r = ChunkReader::new();
            let mut pos = 0;
            while pos < d.len() {
                match r.read(&d[pos..]) {
                    Ok((n, m)) => {
                        pos += n;
                        if m.is_none() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
        }
        // many streams that announce much and deliver nothing
        let mut r = ChunkReader::new();
        let failed = (0..100u8).any(|i| {
            let d = [0, i, 0, 0, 0, 0xff, 0xff, 0xff, 9, 1, 0, 0, 0];
            r.current = None;
            r.read(&d).is_err()
        });
        assert!(failed);
    }
}
