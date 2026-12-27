//! The `rtmp://` and `rtmps://` protocols: publishing to a streaming server, playing from
//! one, and listen mode (being the server for one peer).
//!
//! RTMP carries the payload of FLV tags. Towards the rest of the program both directions
//! are therefore FLV files that cannot seek: the FLV muxer writes into a [`Publisher`],
//! which sends every finished tag as a message, and the FLV demuxer reads from a
//! [`Player`], which makes tags from messages.
//!
//! Written from Adobe's "Real-Time Messaging Protocol (RTMP) specification" 1.0, the FLV
//! file format specification 10.1 and the Enhanced RTMP specification.
pub mod amf;
mod auth;
pub mod chunk;
mod conn;
mod link;
mod options;
mod session;

use amf::Amf;
use chunk::{csid, kind, Message};
use conn::{Conn, Incoming};
use fffmpeg_core::{Error, Input, Options, Output, Result};
pub use options::{parse_url, RtmpOptions, Target};
use std::io::{self, Read, Write};
use std::time::{Duration, Instant};

/// Limit for every step before media flows, when no `-rw_timeout` is given.
const SETUP_TIMEOUT: Duration = Duration::from_secs(30);

/// While publishing, messages of the server are looked for this often.
const POLL_EVERY: Duration = Duration::from_millis(20);

const FLV_HEADER: usize = 9;
const TAG_HEAD: usize = 11;

/// Errors of this crate as I/O errors, for the inside of a reader or writer.
fn to_io(e: Error) -> io::Error {
    match e {
        Error::Io(e) => e,
        Error::InvalidArgument(m) => io::Error::new(io::ErrorKind::InvalidInput, m),
        e => io::Error::other(e.to_string()),
    }
}

fn named(o: &RtmpOptions, e: io::Error) -> io::Error {
    // a server may name the stream it does not want
    let e = match (o.target.playpath.as_str(), e.to_string()) {
        (key, text) if key.len() > 3 && text.contains(key) => io::Error::new(e.kind(), text.replace(key, "***")),
        _ => e,
    };
    link::context(o.target.shown(), e)
}

/// `rtmp://` / `rtmps://` output for [`fffmpeg_core::Output::create_with`].
pub fn open_output(url: &str, options: &Options) -> Result<Output> {
    let o = RtmpOptions::parse(url, options)?;
    let (conn, stream) =
        if o.listen { session::serve(&o, false) } else { session::publish(&o) }.map_err(|e| named(&o, e))?;
    Ok(Output::from_writer(Box::new(Publisher::new(conn, o, stream)), url))
}

/// `rtmp://` / `rtmps://` input for [`fffmpeg_core::Input::open_with`].
pub fn open_input(url: &str, options: &Options) -> Result<Input> {
    let o = RtmpOptions::parse(url, options)?;
    let conn = if o.listen { session::serve(&o, true).map(|(c, _)| c) } else { session::play(&o) }
        .map_err(|e| named(&o, e))?;
    Ok(Input::from_reader(Box::new(Player::new(conn, o)), url))
}

// ---------------------------------------------------------------------------------------
// Sending
// ---------------------------------------------------------------------------------------

/// Finds the tags in an FLV byte stream, however it is cut into writes.
struct TagSplitter {
    buf: Vec<u8>,
    /// Bytes to drop: the file header, and the size field behind each tag.
    skip: usize,
    /// Head of the tag whose body comes next: kind, timestamp, length.
    head: Option<(u8, u32, usize)>,
}

impl TagSplitter {
    fn new() -> TagSplitter {
        TagSplitter { buf: Vec::new(), skip: FLV_HEADER + 4, head: None }
    }

    /// Take `data`, and call `emit(kind, timestamp, body)` for each complete tag.
    fn feed(&mut self, mut data: &[u8], mut emit: impl FnMut(u8, u32, &[u8]) -> io::Result<()>) -> io::Result<()> {
        loop {
            let n = self.skip.min(data.len());
            self.skip -= n;
            data = &data[n..];
            let need = self.head.map_or(TAG_HEAD, |h| h.2);
            // (an empty body is complete without any data)
            if self.skip > 0 || (data.is_empty() && need > 0) {
                return Ok(());
            }
            // A piece that is all there is used where it lies.
            let whole = self.buf.is_empty() && data.len() >= need;
            let n = (need - self.buf.len()).min(data.len());
            if !whole {
                self.buf.extend_from_slice(&data[..n]);
                if self.buf.len() < need {
                    return Ok(());
                }
            }
            let piece = if whole { &data[..n] } else { &self.buf[..] };
            match self.head.take() {
                None => {
                    let h = piece;
                    let len = u32::from_be_bytes([0, h[1], h[2], h[3]]) as usize;
                    self.head = Some((h[0] & 0x1f, u32::from_be_bytes([h[7], h[4], h[5], h[6]]), len));
                }
                Some((kind, ts, _)) => {
                    self.skip = 4;
                    emit(kind, ts, piece)?;
                }
            }
            self.buf.clear();
            data = &data[n..];
        }
    }
}

/// The sending end of a stream. Dropping it ends the stream in good order.
pub struct Publisher {
    conn: Conn,
    options: RtmpOptions,
    stream: u32,
    tags: TagSplitter,
    polled: Instant,
    failed: bool,
}

impl Publisher {
    fn new(conn: Conn, options: RtmpOptions, stream: u32) -> Publisher {
        Publisher { conn, options, stream, tags: TagSplitter::new(), polled: Instant::now(), failed: false }
    }

    /// Look at what the peer had to say. An error if that ends the stream.
    fn check(&mut self) -> io::Result<()> {
        self.polled = Instant::now();
        while let Some(i) = self.conn.poll()? {
            let over = match i {
                Incoming::Command(c) => match session::fatal_status(&c) {
                    Some(why) => Some(format!("the server ended the stream: {why}")),
                    None if matches!(c.name.as_str(), "deleteStream" | "closeStream") => {
                        Some("the player stopped".to_string())
                    }
                    None => None,
                },
                Incoming::Closed => Some("the server closed the connection".to_string()),
                Incoming::Media(_) | Incoming::StreamEof => None,
            };
            if let Some(why) = over {
                return Err(io::Error::new(io::ErrorKind::BrokenPipe, why));
            }
        }
        Ok(())
    }

    fn transmit(&mut self) -> io::Result<()> {
        if let Err(e) = self.conn.send() {
            // The server may have said why it hung up.
            self.check()?;
            return Err(match e.kind() {
                io::ErrorKind::BrokenPipe | io::ErrorKind::ConnectionReset | io::ErrorKind::ConnectionAborted => {
                    io::Error::new(e.kind(), "the server closed the connection")
                }
                _ => e,
            });
        }
        if self.polled.elapsed() >= POLL_EVERY {
            self.check()?;
        }
        Ok(())
    }
}

/// Metadata for a server is a request to store it; a player gets it as it is.
fn metadata_body(body: &[u8], to_server: bool) -> Vec<u8> {
    let set = to_server && amf::split_name(body).is_some_and(|(n, _)| n == "onMetaData");
    let mut out = if set { amf::encode(&[Amf::str("@setDataFrame")]) } else { Vec::new() };
    out.extend_from_slice(body);
    out
}

impl Write for Publisher {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if self.failed {
            return Err(io::ErrorKind::BrokenPipe.into());
        }
        let (conn, stream, to_server) = (&mut self.conn, self.stream, !self.options.listen);
        let mut any = false;
        self.tags.feed(data, |k, ts, body| {
            any = true;
            match k {
                kind::AUDIO => conn.queue(csid::AUDIO, k, ts, stream, body),
                kind::VIDEO => conn.queue(csid::VIDEO, k, ts, stream, body),
                kind::DATA => conn.queue(csid::DATA, k, ts, stream, &metadata_body(body, to_server)),
                _ => {}
            }
            Ok(())
        })?;
        if any {
            if let Err(e) = self.transmit() {
                self.failed = true;
                return Err(named(&self.options, e));
            }
        }
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Drop for Publisher {
    fn drop(&mut self) {
        if self.failed {
            return;
        }
        if self.options.listen {
            session::end_of_play(&mut self.conn, self.stream);
        } else {
            session::unpublish(&mut self.conn, &self.options, self.stream);
        }
    }
}

// ---------------------------------------------------------------------------------------
// Receiving
// ---------------------------------------------------------------------------------------

/// Append an FLV tag.
fn push_tag(out: &mut Vec<u8>, kind: u8, ts: u32, parts: &[&[u8]]) {
    let len: usize = parts.iter().map(|p| p.len()).sum();
    let (l, t) = ((len as u32).to_be_bytes(), ts.to_be_bytes());
    out.reserve(len + TAG_HEAD + 4);
    out.extend_from_slice(&[kind, l[1], l[2], l[3], t[1], t[2], t[3], t[0], 0, 0, 0]);
    for p in parts {
        out.extend_from_slice(p);
    }
    out.extend_from_slice(&((len + TAG_HEAD) as u32).to_be_bytes());
}

/// Append the tag(s) made from a media message.
fn message_to_tags(out: &mut Vec<u8>, m: &Message) {
    match m.kind {
        kind::AUDIO | kind::VIDEO if !m.body.is_empty() => push_tag(out, m.kind, m.ts, &[&m.body]),
        kind::DATA | kind::DATA_AMF3 => {
            // (the AMF3 form has a format byte in front)
            let body = if m.kind == kind::DATA_AMF3 { m.body.get(1..).unwrap_or(&[]) } else { &m.body[..] };
            let body = match amf::split_name(body) {
                Some((n, rest)) if n == "@setDataFrame" => rest,
                Some((n, _)) if n.starts_with('|') => return, // |RtmpSampleAccess
                Some(_) => body,
                None => return,
            };
            push_tag(out, kind::DATA, m.ts, &[body]);
        }
        kind::AGGREGATE => {
            // FLV tags in one message; their times are relative to the first one.
            let (mut d, mut base) = (&m.body[..], None);
            while d.len() >= TAG_HEAD {
                let len = u32::from_be_bytes([0, d[1], d[2], d[3]]) as usize;
                let ts = u32::from_be_bytes([d[7], d[4], d[5], d[6]]);
                let Some(body) = d.get(TAG_HEAD..TAG_HEAD + len) else { break };
                let base = *base.get_or_insert(ts);
                push_tag(out, d[0] & 0x1f, m.ts.wrapping_add(ts.wrapping_sub(base)), &[body]);
                d = d.get(TAG_HEAD + len + 4..).unwrap_or(&[]);
            }
        }
        _ => {}
    }
}

/// The stream flags of the FLV header (4 audio, 1 video) as far as the metadata tells.
fn announced(m: &Message) -> Option<u8> {
    let mut tag = Vec::new();
    message_to_tags(&mut tag, m);
    let values = amf::decode(tag.get(TAG_HEAD..tag.len().saturating_sub(4))?);
    let o = values.iter().find(|v| matches!(v, Amf::Object(_) | Amf::EcmaArray(_)))?;
    let has = |keys: &[&str]| {
        keys.iter().any(|k| match o.get(k) {
            Some(Amf::Number(n)) => *n > 0.0,
            Some(Amf::String(s)) => !s.is_empty(),
            Some(Amf::Bool(b)) => *b,
            _ => false,
        })
    };
    let audio = has(&["audiocodecid", "audiosamplerate", "hasAudio"]);
    let video = has(&["videocodecid", "width", "hasVideo"]);
    Some((audio as u8) << 2 | video as u8)
}

/// The receiving end of a stream: an FLV file that is being written as we read.
pub struct Player {
    conn: Conn,
    options: RtmpOptions,
    /// FLV bytes not handed out yet.
    out: Vec<u8>,
    pos: usize,
    begun: bool,
    over: bool,
}

impl Player {
    fn new(conn: Conn, options: RtmpOptions) -> Player {
        Player { conn, options, out: Vec::new(), pos: 0, begun: false, over: false }
    }

    /// Wait for a message that has something for `out`, or for the end.
    fn more(&mut self) -> io::Result<()> {
        self.out.clear();
        self.out.shrink_to(1 << 20);
        self.pos = 0;
        while self.out.is_empty() && !self.over {
            let i = self.conn.recv(self.conn.timeout())?;
            self.over = session::ends_input(&i)?;
            if matches!(i, Incoming::Closed) && !fffmpeg_core::io::interrupted() {
                crate::log::warning!(
                    "{}: the connection ended without the stream being ended first",
                    self.options.target.shown()
                );
            }
            let Incoming::Media(m) = i else { continue };
            if !self.begun {
                self.begun = true;
                let flags = if matches!(m.kind, kind::DATA | kind::DATA_AMF3) { announced(&m) } else { None };
                self.out.extend_from_slice(&[b'F', b'L', b'V', 1, flags.unwrap_or(0), 0, 0, 0, 9, 0, 0, 0, 0]);
            }
            message_to_tags(&mut self.out, &m);
        }
        Ok(())
    }
}

impl Read for Player {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.pos == self.out.len() {
            self.more().map_err(|e| named(&self.options, e))?;
        }
        let n = buf.len().min(self.out.len() - self.pos);
        buf[..n].copy_from_slice(&self.out[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

impl Drop for Player {
    fn drop(&mut self) {
        self.conn.close();
    }
}

#[cfg(test)]
pub(crate) mod testutil {
    /// Reproducible noise for tests with damaged input.
    pub struct Rng(pub u64);
    impl Rng {
        pub fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tags_in_any_pieces() {
        let mut flv = b"FLV\x01\x05\0\0\0\x09\0\0\0\0".to_vec();
        let big = vec![7u8; 5000];
        push_tag(&mut flv, 18, 0, &[b"meta"]);
        push_tag(&mut flv, 9, 0x0123_4567, &[&big]);
        push_tag(&mut flv, 9, 5, &[]);
        push_tag(&mut flv, 8, 0xffff_ffff, &[b"a", b"b"]);
        let want: Vec<(u8, u32, Vec<u8>)> =
            vec![(18, 0, b"meta".to_vec()), (9, 0x0123_4567, big), (9, 5, vec![]), (8, u32::MAX, b"ab".to_vec())];
        for step in [1, 3, 11, 13, 4096, flv.len()] {
            let mut got = Vec::new();
            let mut s = TagSplitter::new();
            for part in flv.chunks(step) {
                s.feed(part, |k, ts, b| {
                    got.push((k, ts, b.to_vec()));
                    Ok(())
                })
                .unwrap();
            }
            assert_eq!(got, want, "pieces of {step}");
        }
    }

    #[test]
    fn metadata_both_ways() {
        let props = vec![("width".to_string(), Amf::Number(640.0)), ("audiocodecid".to_string(), Amf::Number(10.0))];
        let body = amf::encode(&[Amf::str("onMetaData"), Amf::EcmaArray(props)]);
        assert_eq!(metadata_body(&body, false), body);
        let sent = metadata_body(&body, true);
        assert_eq!(amf::decode(&sent)[0], Amf::str("@setDataFrame"));
        let m = Message { kind: kind::DATA, ts: 3, stream: 1, body: sent };
        assert_eq!(announced(&m), Some(5));
        let (mut a, mut b) = (Vec::new(), Vec::new());
        message_to_tags(&mut a, &m);
        push_tag(&mut b, 18, 3, &[&body]);
        assert_eq!(a, b);
        // other data messages are passed on, access flags and noise are not
        let other = amf::encode(&[Amf::str("onTextData"), Amf::Null]);
        assert_eq!(metadata_body(&other, true), other);
        for junk in [amf::encode(&[Amf::str("|RtmpSampleAccess"), Amf::Bool(true)]), vec![0xff; 9], vec![]] {
            a.clear();
            message_to_tags(&mut a, &Message { kind: kind::DATA, ts: 0, stream: 1, body: junk });
            assert!(a.is_empty());
        }
    }

    #[test]
    fn aggregate_messages() {
        let mut body = Vec::new();
        push_tag(&mut body, 8, 100, &[b"one"]);
        push_tag(&mut body, 9, 140, &[b"two"]);
        let mut out = Vec::new();
        message_to_tags(&mut out, &Message { kind: kind::AGGREGATE, ts: 5000, stream: 1, body: body.clone() });
        let mut want = Vec::new();
        push_tag(&mut want, 8, 5000, &[b"one"]);
        push_tag(&mut want, 9, 5040, &[b"two"]);
        assert_eq!(out, want);
        for n in 0..body.len() {
            message_to_tags(&mut out, &Message { kind: kind::AGGREGATE, ts: 0, stream: 1, body: body[..n].to_vec() });
        }
    }
}
