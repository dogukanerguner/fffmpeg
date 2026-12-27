//! Messages over a connection: the handshake, protocol control (chunk size, acknowledgements,
//! pings) and commands. What is left for the callers is who says what, and media.
use super::amf::{self, Amf};
use super::chunk::{csid, kind, ChunkReader, ChunkWriter, Message};
use super::link::{context, Link};
use std::io;
use std::time::{Duration, Instant};

const HANDSHAKE: usize = 1536;
/// The chunk size we send with. Large enough to cost nothing, and what the usual
/// streaming programs use, so that every server has seen it.
pub const CHUNK_SIZE: usize = 4096;
/// The acknowledgement window we announce.
const WINDOW: u32 = 2_500_000;
const READ_BUF: usize = 64 * 1024;

/// User control events.
mod event {
    pub const STREAM_BEGIN: u16 = 0;
    pub const STREAM_EOF: u16 = 1;
    pub const SET_BUFFER_LENGTH: u16 = 3;
    pub const PING_REQUEST: u16 = 6;
    pub const PING_RESPONSE: u16 = 7;
}

/// A command message: name, transaction id, and what follows (command object, arguments).
#[derive(Clone, Debug)]
pub struct Command {
    pub name: String,
    pub id: f64,
    pub args: Vec<Amf>,
}

impl Command {
    fn parse(m: &Message) -> Option<Command> {
        // AMF3 commands start with a format byte and then are AMF0 all the same.
        let body = if m.kind == kind::COMMAND_AMF3 { m.body.get(1..)? } else { &m.body[..] };
        let mut v = amf::decode(body).into_iter();
        let Some(Amf::String(name)) = v.next() else { return None };
        let id = v.next().and_then(|v| v.as_f64()).unwrap_or(0.0);
        Some(Command { name, id, args: v.collect() })
    }

    /// Argument `i` as a string (0 is the first one behind the command object).
    pub fn text(&self, i: usize) -> Option<&str> {
        self.args.get(i + 1).and_then(Amf::as_str)
    }

    /// The information object of a status: `(level, code, description)`.
    pub fn info(&self) -> (&str, &str, &str) {
        let o = self.args.iter().find(|a| a.get("code").is_some() || a.get("description").is_some());
        let get = |k: &str| o.and_then(|o| o.get(k)).and_then(Amf::as_str).unwrap_or("");
        (get("level"), get("code"), get("description"))
    }

    /// The reason of a refusal, for people.
    pub fn reason(&self) -> String {
        match self.info() {
            (_, "", "") => "no reason given".to_string(),
            (_, code, "") => code.to_string(),
            (_, "", text) => text.to_string(),
            (_, code, text) => format!("{code}: {text}"),
        }
    }
}

/// What arrives, after protocol control has been dealt with.
pub enum Incoming {
    Command(Command),
    /// Audio, video, data or aggregate.
    Media(Message),
    /// The server says that the stream is over.
    StreamEof,
    /// The connection was closed.
    Closed,
}

pub struct Conn {
    link: Link,
    reader: ChunkReader,
    writer: ChunkWriter,
    buf: Vec<u8>,
    pos: usize,
    end: usize,
    /// Messages waiting to be sent.
    out: Vec<u8>,
    /// Acknowledge at the latest after this many bytes.
    ack_every: u64,
    acked: u64,
}

fn refused(what: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what.into())
}

/// Filler for the handshake. It has to look different every time, not to be secret.
fn noise(out: &mut [u8]) {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos()) as u64;
    let mut x = t ^ ((std::process::id() as u64) << 32) | 1;
    for c in out.chunks_mut(8) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        c.copy_from_slice(&x.to_le_bytes()[..c.len()]);
    }
}

impl Conn {
    fn new(link: Link) -> Conn {
        Conn {
            link,
            reader: ChunkReader::new(),
            writer: ChunkWriter::new(),
            buf: vec![0; READ_BUF],
            pos: 0,
            end: 0,
            out: Vec::new(),
            ack_every: WINDOW as u64 / 2,
            acked: 0,
        }
    }

    /// The first half of a handshake message: time, zeros (no version: this is the plain
    /// handshake, without digests), noise.
    fn hello() -> [u8; HANDSHAKE] {
        let mut b = [0u8; HANDSHAKE];
        noise(&mut b[8..]);
        b
    }

    /// Fill `out` from the connection.
    fn read_exact(&mut self, out: &mut [u8], until: Instant) -> io::Result<()> {
        let mut done = 0;
        while done < out.len() {
            if self.pos == self.end && !self.fill(Some(until.saturating_duration_since(Instant::now())))? {
                return Err(io::Error::new(
                    io::ErrorKind::ConnectionReset,
                    "the connection was closed during the RTMP handshake",
                ));
            }
            let n = (out.len() - done).min(self.end - self.pos);
            out[done..done + n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
            self.pos += n;
            done += n;
        }
        Ok(())
    }

    /// The version byte of the peer.
    fn read_version(&mut self, until: Instant) -> io::Result<()> {
        let mut v = [0u8];
        self.read_exact(&mut v, until)?;
        match v[0] {
            3 => Ok(()),
            b'H' => Err(refused("the server answered with HTTP, not RTMP")),
            6 | 8 | 9 => Err(refused("the peer asks for encrypted RTMP (RTMPE), which is not supported")),
            0x15 | 0x16 => Err(refused("the peer speaks TLS: use rtmps://")),
            v => Err(refused(format!("not an RTMP peer (handshake version {v})"))),
        }
    }

    /// Handshake as the side that connected.
    pub fn client(link: Link, limit: Duration) -> io::Result<Conn> {
        let until = Instant::now() + limit;
        let mut c = Conn::new(link);
        let c1 = Conn::hello();
        let mut first = vec![3u8];
        first.extend_from_slice(&c1);
        c.link.write_all(&first)?;
        c.read_version(until)?;
        let mut s1 = [0u8; HANDSHAKE];
        c.read_exact(&mut s1, until)?;
        c.link.write_all(&s1)?;
        // The echo of ours is not checked: servers with the digest handshake send
        // something else.
        c.read_exact(&mut s1, until)?;
        Ok(c)
    }

    /// Handshake as the side that was connected to.
    pub fn server(link: Link, limit: Duration) -> io::Result<Conn> {
        let until = Instant::now() + limit;
        let mut c = Conn::new(link);
        c.read_version(until)?;
        let mut c1 = [0u8; HANDSHAKE];
        c.read_exact(&mut c1, until)?;
        let mut answer = vec![3u8];
        answer.extend_from_slice(&Conn::hello());
        answer.extend_from_slice(&c1);
        c.link.write_all(&answer)?;
        c.read_exact(&mut c1, until)?;
        Ok(c)
    }

    pub fn timeout(&self) -> Option<Duration> {
        self.link.timeout()
    }

    /// Get more bytes. False: the connection is closed.
    fn fill(&mut self, limit: Option<Duration>) -> io::Result<bool> {
        self.make_room();
        let n = self.link.read(&mut self.buf[self.end..], limit)?;
        self.end += n;
        Ok(n > 0)
    }

    fn make_room(&mut self) {
        // The parser leaves less than a chunk header behind.
        self.buf.copy_within(self.pos..self.end, 0);
        self.end -= self.pos;
        self.pos = 0;
    }

    /// Queue a message.
    pub fn queue(&mut self, csid: u8, kind: u8, ts: u32, stream: u32, body: &[u8]) {
        self.writer.write(&mut self.out, csid, kind, ts, stream, body);
    }

    pub fn queue_command(&mut self, stream: u32, values: &[Amf]) {
        let cs = if stream == 0 { csid::COMMAND } else { csid::STREAM_COMMAND };
        self.queue(cs, kind::COMMAND, 0, stream, &amf::encode(values));
    }

    /// Send what is queued.
    pub fn send(&mut self) -> io::Result<()> {
        if self.out.is_empty() {
            return Ok(());
        }
        let r = self.link.write_all(&self.out);
        self.out.clear();
        // One big picture must not keep its memory for the rest of a stream.
        self.out.shrink_to(1 << 20);
        r
    }

    fn control(&mut self, kind: u8, value: u32) {
        self.queue(csid::CONTROL, kind, 0, 0, &value.to_be_bytes());
    }

    fn user_control(&mut self, event: u16, values: &[u32]) {
        let mut b = event.to_be_bytes().to_vec();
        for v in values {
            b.extend_from_slice(&v.to_be_bytes());
        }
        self.queue(csid::CONTROL, kind::USER_CONTROL, 0, 0, &b);
    }

    pub fn queue_chunk_size(&mut self) {
        self.control(kind::SET_CHUNK_SIZE, CHUNK_SIZE as u32);
        self.writer.set_chunk_size(CHUNK_SIZE);
    }

    pub fn queue_window(&mut self) {
        self.control(kind::WINDOW_ACK_SIZE, WINDOW);
    }

    pub fn queue_peer_bandwidth(&mut self) {
        let mut b = WINDOW.to_be_bytes().to_vec();
        b.push(2); // dynamic
        self.queue(csid::CONTROL, kind::SET_PEER_BANDWIDTH, 0, 0, &b);
    }

    pub fn queue_buffer_length(&mut self, stream: u32, ms: u32) {
        self.user_control(event::SET_BUFFER_LENGTH, &[stream, ms]);
    }

    pub fn queue_stream_begin(&mut self, stream: u32) {
        self.user_control(event::STREAM_BEGIN, &[stream]);
    }

    pub fn queue_stream_eof(&mut self, stream: u32) {
        self.user_control(event::STREAM_EOF, &[stream]);
    }

    /// The next message that is not protocol control. With `wait` unset nothing is waited
    /// for, and `None` means that nothing (complete) is there.
    fn next(&mut self, wait: Option<Option<Duration>>) -> io::Result<Option<Incoming>> {
        loop {
            while self.pos < self.end {
                let (n, m) = self.reader.read(&self.buf[self.pos..self.end])?;
                self.pos += n;
                let Some(m) = m else { break };
                if let Some(i) = self.handle(m) {
                    return Ok(Some(i));
                }
            }
            if self.link.received - self.acked >= self.ack_every {
                self.acked = self.link.received;
                self.control(kind::ACK, self.acked as u32);
            }
            // Answers (acknowledgements, pings). A peer that has gone away is noticed by
            // the read that follows.
            let _ = self.send();
            self.make_room();
            let n = match wait {
                Some(limit) => self.link.read(&mut self.buf[self.end..], limit)?,
                None => match self.link.poll(&mut self.buf[self.end..])? {
                    Some(n) => n,
                    None => return Ok(None),
                },
            };
            if n == 0 {
                return Ok(Some(Incoming::Closed));
            }
            self.end += n;
        }
    }

    pub fn recv(&mut self, limit: Option<Duration>) -> io::Result<Incoming> {
        Ok(self.next(Some(limit))?.expect("a wait ends with a message or an error"))
    }

    pub fn poll(&mut self) -> io::Result<Option<Incoming>> {
        self.next(None)
    }

    /// Protocol control is answered here; everything else is returned.
    fn handle(&mut self, m: Message) -> Option<Incoming> {
        let word = |at: usize| m.body.get(at..at + 4).map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]));
        match m.kind {
            kind::WINDOW_ACK_SIZE => {
                if let Some(w) = word(0).filter(|w| *w > 0) {
                    // Half of the window: some servers stop sending right at its end.
                    self.ack_every = (w as u64 / 2).max(1);
                }
            }
            kind::SET_PEER_BANDWIDTH => self.queue_window(),
            kind::USER_CONTROL => {
                let event = m.body.get(..2).map(|b| u16::from_be_bytes([b[0], b[1]]));
                match event {
                    Some(event::PING_REQUEST) => self.user_control(event::PING_RESPONSE, &[word(2).unwrap_or(0)]),
                    Some(event::STREAM_EOF) => return Some(Incoming::StreamEof),
                    _ => {}
                }
            }
            kind::COMMAND | kind::COMMAND_AMF3 => {
                let c = Command::parse(&m)?;
                // Not the arguments: they may name a stream key.
                match c.info() {
                    ("", "", "") => crate::log::verbose!("rtmp: received {}", c.name),
                    _ => crate::log::verbose!("rtmp: received {}: {}", c.name, c.reason()),
                }
                return Some(Incoming::Command(c));
            }
            kind::AUDIO | kind::VIDEO | kind::DATA | kind::DATA_AMF3 | kind::AGGREGATE => {
                return Some(Incoming::Media(m))
            }
            _ => {}
        }
        None
    }

    /// Wait for the answer to command `id`, or for one that `accept` takes. Errors the
    /// peer reports in between end the wait.
    pub fn wait_for(
        &mut self,
        what: &str,
        limit: Duration,
        mut accept: impl FnMut(&Command) -> Option<io::Result<()>>,
    ) -> io::Result<Command> {
        let until = Instant::now() + limit;
        loop {
            let left = until.saturating_duration_since(Instant::now());
            let c = match self.recv(Some(left)) {
                Ok(Incoming::Command(c)) => c,
                Ok(Incoming::Closed) => {
                    return Err(if fffmpeg_core::io::interrupted() {
                        io::Error::other("stopped while waiting for the server")
                    } else {
                        io::Error::new(
                            io::ErrorKind::ConnectionAborted,
                            format!("the peer closed the connection while {what}"),
                        )
                    })
                }
                Ok(_) => continue,
                // (hung up in the dialogue, with or without good manners, see `session::refusal`)
                Err(e) if e.kind() == io::ErrorKind::ConnectionReset => {
                    let e = context(what, e);
                    return Err(io::Error::new(io::ErrorKind::ConnectionAborted, e.to_string()));
                }
                Err(e) => return Err(context(what, e)),
            };
            match accept(&c) {
                Some(Ok(())) => return Ok(c),
                Some(Err(e)) => return Err(e),
                None => {}
            }
        }
    }

    /// Finish the connection.
    pub fn close(&mut self) {
        let _ = self.send();
        self.link.close(Duration::from_secs(2));
    }
}
