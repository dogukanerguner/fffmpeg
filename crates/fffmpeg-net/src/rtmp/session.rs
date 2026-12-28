//! The command dialogue that comes before media: connecting, publishing and playing as a
//! client, and answering one client in listen mode.
use super::amf::Amf;
use super::auth::{self, Next};
use super::conn::{Command, Conn, Incoming};
use super::options::{Live, RtmpOptions};
use super::SETUP_TIMEOUT;
use crate::link::Link;
use crate::log::{verbose, warning};
use std::io;

/// The message stream id we give out in listen mode.
const STREAM: u32 = 1;

fn text(k: &str, v: &str) -> (String, Amf) {
    (k.to_string(), Amf::str(v))
}

fn number(k: &str, v: f64) -> (String, Amf) {
    (k.to_string(), Amf::Number(v))
}

/// The kind of the error tells who connects again (`-reconnect 1`) what to expect:
/// `PermissionDenied` will not get better by trying again. `ResourceBusy` may: the stream
/// exists already, perhaps as the remains of our own last connection. So may
/// `ConnectionAborted`, a server that hangs up in the middle of the dialogue, although that
/// is also how the big services answer a wrong key.
fn refusal(what: &str, c: &Command) -> io::Error {
    let (_, code, text) = c.info();
    let text = text.to_ascii_lowercase();
    let is = |parts: &[&str]| parts.iter().any(|p| code.contains(p));
    let kind = if is(&["Rejected", "InvalidApp", "Unauthorized", "Denied"]) || text.contains("auth") {
        io::ErrorKind::PermissionDenied
    } else {
        io::ErrorKind::ResourceBusy
    };
    io::Error::new(kind, format!("the server refused {what}: {}", c.reason()))
}

/// A status that ends things: an error, or the server closing the connection.
pub fn fatal_status(c: &Command) -> Option<String> {
    let (level, code, _) = c.info();
    let ends = level == "error"
        || matches!(code, "NetConnection.Connect.Closed" | "NetConnection.Connect.Rejected" | "NetStream.Failed");
    (matches!(c.name.as_str(), "onStatus" | "_error" | "close") && (ends || c.name == "close")).then(|| c.reason())
}

/// Connect to the application, with a user name and password if the server asks for them.
fn connect(o: &RtmpOptions, publish: bool) -> io::Result<Conn> {
    let mut query = String::new();
    // the server names a scheme, then sends a challenge, then decides
    for _ in 0..3 {
        let (e, description) = match connect_once(o, publish, &query)? {
            Ok(c) => return Ok(c),
            Err(refused) => refused,
        };
        let user = o.target.user.as_ref().map(|(n, p)| (n.as_str(), p.as_str()));
        match auth::next(&description, user, &o.target.app, &nonce()) {
            Next::Retry(q) if q != query => query = q,
            Next::Fail(why) => return Err(io::Error::new(io::ErrorKind::PermissionDenied, format!("{why} ({e})"))),
            _ => return Err(e),
        }
        verbose!("rtmp: the server wants authentication, connecting again");
    }
    Err(io::Error::new(io::ErrorKind::PermissionDenied, "the server keeps asking for authentication"))
}

/// Eight hex digits nobody can foresee.
fn nonce() -> String {
    use std::hash::{BuildHasher, Hasher};
    // (the keys of the hasher are random)
    format!("{:08x}", std::collections::hash_map::RandomState::new().build_hasher().finish() as u32)
}

/// Connect, shake hands and send `connect`. `publish` tells the two client roles apart;
/// `query` goes behind the name of the application. The inner error is a refusal by the
/// server, with its description.
fn connect_once(o: &RtmpOptions, publish: bool, query: &str) -> io::Result<Result<Conn, (io::Error, String)>> {
    let t = &o.target;
    let extended = |s: &str| match query {
        "" => s.to_string(),
        q => format!("{s}{}{q}", if s.contains('?') { '&' } else { '?' }),
    };
    let limit = o.rw_timeout.unwrap_or(SETUP_TIMEOUT);
    let link = Link::connect(&o.link(), &t.host, t.port, t.tls)?;
    let mut c = Conn::client(link, limit)?;
    verbose!("rtmp: handshake done, connecting to application '{}'", t.shown_app());

    // Ingest servers look at the name in the version: encoders call themselves FMLE.
    let flashver = o
        .flashver
        .clone()
        .unwrap_or_else(|| if publish { "FMLE/3.0 (compatible; FFFmpeg)" } else { "LNX 9,0,124,2" }.to_string());
    let mut p = vec![text("app", &extended(&t.app))];
    if publish {
        p.push(text("type", "nonprivate"));
    }
    p.push(text("flashVer", &flashver));
    if let Some(u) = &o.swf_url {
        p.push(text("swfUrl", u));
    }
    p.push(text("tcUrl", &extended(&t.tcurl)));
    if !publish {
        // What the player can do, as bit masks (everything).
        p.push(("fpad".to_string(), Amf::Bool(false)));
        p.push(number("capabilities", 15.0));
        p.push(number("audioCodecs", 4071.0));
        p.push(number("videoCodecs", 252.0));
        p.push(number("videoFunction", 1.0));
        if let Some(u) = &o.page_url {
            p.push(text("pageUrl", u));
        }
    }
    if !o.fourccs.is_empty() {
        p.push(("fourCcList".to_string(), Amf::Array(o.fourccs.iter().map(Amf::str).collect())));
    }
    let mut command = vec![Amf::str("connect"), Amf::Number(1.0), Amf::Object(p)];
    command.extend(o.conn.iter().cloned());
    c.queue_command(0, &command);
    c.send()?;
    let mut refused = None;
    let answer = c.wait_for("connecting to the application", limit, |r| match r.name.as_str() {
        "_result" if r.id == 1.0 => Some(Ok(())),
        _ if r.name == "_error" || fatal_status(r).is_some() => {
            refused = Some(r.info().2.to_string());
            Some(Err(refusal(&format!("the application '{}'", t.shown_app()), r)))
        }
        _ => None,
    });
    if let Err(e) = answer {
        return match refused {
            Some(description) => Ok(Err((e, description))),
            None => Err(e),
        };
    }
    c.queue_window();
    c.queue_chunk_size();
    Ok(Ok(c))
}

/// Wait for the stream id that `createStream` (transaction `id`) asks for.
fn created(c: &mut Conn, limit: std::time::Duration, id: f64) -> io::Result<u32> {
    let r = c.wait_for("creating a stream", limit, |r| match r.name.as_str() {
        "_result" if r.id == id => Some(Ok(())),
        "_error" if r.id == id => Some(Err(refusal("to create a stream", r))),
        // Answers to releaseStream and FCPublish, errors included, mean nothing.
        "_error" => None,
        _ => fatal_status(r).map(|_| Err(refusal("to create a stream", r))),
    })?;
    Ok(r.args.get(1).and_then(Amf::as_f64).filter(|n| *n >= 0.0 && *n <= u32::MAX as f64).unwrap_or(1.0) as u32)
}

/// Become the publisher of a stream. Returns the connection and the message stream id.
pub fn publish(o: &RtmpOptions) -> io::Result<(Conn, u32)> {
    let limit = o.rw_timeout.unwrap_or(SETUP_TIMEOUT);
    let key = &o.target.playpath;
    let mut c = connect(o, true)?;
    c.queue_command(0, &[Amf::str("releaseStream"), Amf::Number(2.0), Amf::Null, Amf::str(key)]);
    c.queue_command(0, &[Amf::str("FCPublish"), Amf::Number(3.0), Amf::Null, Amf::str(key)]);
    c.queue_command(0, &[Amf::str("createStream"), Amf::Number(4.0), Amf::Null]);
    c.send()?;
    let stream = created(&mut c, limit, 4.0)?;
    c.queue_command(stream, &[Amf::str("publish"), Amf::Number(5.0), Amf::Null, Amf::str(key), Amf::str("live")]);
    c.send()?;
    // (YouTube, Twitch and Facebook answer an unknown key by hanging up)
    c.wait_for("starting to publish (is the stream key right?)", limit, |r| match r.info().1 {
        "NetStream.Publish.Start" if r.name == "onStatus" => Some(Ok(())),
        _ if fatal_status(r).is_some() && (r.name != "_error" || r.id == 5.0) => {
            Some(Err(refusal("the stream (check the stream key)", r)))
        }
        _ => None,
    })?;
    verbose!("rtmp: publishing (message stream {stream})");
    Ok((c, stream))
}

/// End a published stream.
pub fn unpublish(c: &mut Conn, o: &RtmpOptions, stream: u32) {
    c.queue_command(0, &[Amf::str("FCUnpublish"), Amf::Number(6.0), Amf::Null, Amf::str(&o.target.playpath)]);
    c.queue_command(0, &[Amf::str("deleteStream"), Amf::Number(7.0), Amf::Null, Amf::Number(stream as f64)]);
    c.close();
}

/// Play a stream: media follows on the returned connection.
pub fn play(o: &RtmpOptions) -> io::Result<Conn> {
    let limit = o.rw_timeout.unwrap_or(SETUP_TIMEOUT);
    let mut c = connect(o, false)?;
    let mut id = 2.0;
    if let Some(name) = o.subscribe.as_ref().or((o.live == Live::Now).then_some(&o.target.playpath)) {
        // Some content networks deliver a live stream only after this.
        c.queue_command(0, &[Amf::str("FCSubscribe"), Amf::Number(id), Amf::Null, Amf::str(name)]);
        id += 1.0;
    }
    c.queue_command(0, &[Amf::str("createStream"), Amf::Number(id), Amf::Null]);
    c.send()?;
    let stream = created(&mut c, limit, id)?;
    let start = match o.live {
        Live::Any => -2000.0,
        Live::Now => -1000.0,
        Live::Recorded => 0.0,
    };
    let name = Amf::str(&o.target.playpath);
    c.queue_command(stream, &[Amf::str("play"), Amf::Number(id + 1.0), Amf::Null, name, Amf::Number(start)]);
    c.queue_buffer_length(stream, o.buffer_ms);
    c.send()?;
    c.wait_for("starting to play", limit, |r| match r.info().1 {
        "NetStream.Play.Start" | "NetStream.Play.Reset" if r.name == "onStatus" => Some(Ok(())),
        _ => fatal_status(r).map(|_| Err(refusal("to play the stream", r))),
    })?;
    verbose!("rtmp: playing (message stream {stream})");
    Ok(c)
}

fn status(c: &mut Conn, stream: u32, code: &str, description: &str) {
    let info = Amf::Object(vec![text("level", "status"), text("code", code), text("description", description)]);
    c.queue_command(stream, &[Amf::str("onStatus"), Amf::Number(0.0), Amf::Null, info]);
}

/// Listen mode: wait for a client and answer it until it publishes (`want_publisher`) or
/// plays. Returns the connection and the message stream id.
pub fn serve(o: &RtmpOptions, want_publisher: bool) -> io::Result<(Conn, u32)> {
    let limit = o.rw_timeout.unwrap_or(SETUP_TIMEOUT);
    let t = &o.target;
    let link = Link::accept(&o.link(), &t.host, t.port, t.tls)?;
    let mut c = Conn::server(link, limit)?;
    loop {
        let r = c.wait_for("waiting for the commands of the client", limit, |_| Some(Ok(())))?;
        let result = |v: Amf| [Amf::str("_result"), Amf::Number(r.id), Amf::Null, v];
        match r.name.as_str() {
            "connect" => {
                let app = r.args.first().and_then(|o| o.get("app")).and_then(Amf::as_str).unwrap_or("");
                if app.trim_end_matches('/') != t.app {
                    warning!("rtmp: the client asks for another application, this is '{}'", t.shown_app());
                }
                c.queue_window();
                c.queue_peer_bandwidth();
                c.queue_stream_begin(0);
                c.queue_chunk_size();
                let server = Amf::Object(vec![text("fmsVer", "FMS/3,0,1,123"), number("capabilities", 31.0)]);
                let info = Amf::Object(vec![
                    text("level", "status"),
                    text("code", "NetConnection.Connect.Success"),
                    text("description", "Connection succeeded."),
                    number("objectEncoding", 0.0),
                ]);
                c.queue_command(0, &[Amf::str("_result"), Amf::Number(r.id), server, info]);
            }
            "createStream" => c.queue_command(0, &result(Amf::Number(STREAM as f64))),
            "FCPublish" => {
                c.queue_command(0, &[Amf::str("onFCPublish"), Amf::Number(0.0), Amf::Null]);
                c.queue_command(0, &result(Amf::Undefined));
            }
            "publish" | "play" => {
                let publisher = r.name == "publish";
                if publisher != want_publisher {
                    let (code, text) = match publisher {
                        true => ("NetStream.Publish.BadName", "This server only plays a stream."),
                        false => ("NetStream.Play.StreamNotFound", "This server only takes a stream."),
                    };
                    let info = Amf::Object(vec![
                        self::text("level", "error"),
                        self::text("code", code),
                        self::text("description", text),
                    ]);
                    c.queue_command(STREAM, &[Amf::str("onStatus"), Amf::Number(0.0), Amf::Null, info]);
                    c.close();
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("the client wants to {}, which this end does as well", r.name),
                    ));
                }
                if r.text(0).unwrap_or("") != t.playpath {
                    // Not which one: it may be a secret key.
                    warning!("rtmp: the client names another stream than the URL does; it is accepted");
                }
                c.queue_stream_begin(STREAM);
                if publisher {
                    status(&mut c, STREAM, "NetStream.Publish.Start", "Publishing.");
                } else {
                    status(&mut c, STREAM, "NetStream.Play.Reset", "Playing and resetting.");
                    status(&mut c, STREAM, "NetStream.Play.Start", "Started playing.");
                }
                c.send()?;
                return Ok((c, STREAM));
            }
            // releaseStream, getStreamLength, _checkbw, ...
            _ if r.id != 0.0 => c.queue_command(0, &result(Amf::Null)),
            _ => {}
        }
        c.send()?;
    }
}

/// End the stream a player was served.
pub fn end_of_play(c: &mut Conn, stream: u32) {
    c.queue_stream_eof(stream);
    status(c, stream, "NetStream.Play.Stop", "Stopped playing.");
    c.close();
}

/// Does this message end the stream we receive? `Err`: with an error.
pub fn ends_input(i: &Incoming) -> io::Result<bool> {
    match i {
        Incoming::Media(_) => Ok(false),
        Incoming::StreamEof | Incoming::Closed => Ok(true),
        Incoming::Command(c) => {
            let code = c.info().1;
            if matches!(code, "NetStream.Play.Stop" | "NetStream.Play.UnpublishNotify" | "NetStream.Play.Complete")
                || matches!(c.name.as_str(), "deleteStream" | "closeStream" | "FCUnpublish")
            {
                return Ok(true);
            }
            match fatal_status(c) {
                Some(why) => Err(io::Error::other(format!("the server ended the stream: {why}"))),
                None => Ok(false),
            }
        }
    }
}
