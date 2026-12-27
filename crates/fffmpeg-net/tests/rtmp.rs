//! The RTMP protocol against itself and against scripted peers, in one process.
#![cfg(feature = "sockets")]
use fffmpeg_core::{Input, Options, Output};
use fffmpeg_net::rtmp::amf::{self, Amf};
use fffmpeg_net::rtmp::chunk::{ChunkReader, ChunkWriter, Message};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::Duration;

fn opts(pairs: &[(&str, &str)]) -> Options {
    let mut o = Options::new();
    for (k, v) in pairs {
        o.set(*k, *v);
    }
    o
}

fn tag(kind: u8, ts: u32, body: &[u8]) -> Vec<u8> {
    let (l, t) = ((body.len() as u32).to_be_bytes(), ts.to_be_bytes());
    let mut v = vec![kind, l[1], l[2], l[3], t[1], t[2], t[3], t[0], 0, 0, 0];
    v.extend_from_slice(body);
    v.extend_from_slice(&(body.len() as u32 + 11).to_be_bytes());
    v
}

/// An FLV file with metadata, small and large tags, and a clock that passes 2^24 ms and
/// wraps around 2^32.
fn flv() -> Vec<u8> {
    let meta = amf::encode(&[
        Amf::str("onMetaData"),
        Amf::EcmaArray(vec![("width".into(), Amf::Number(64.0)), ("audiocodecid".into(), Amf::Number(10.0))]),
    ]);
    let mut f = b"FLV\x01\x05\0\0\0\x09\0\0\0\0".to_vec();
    f.extend(tag(18, 0, &meta));
    let clock = [0u32, 40, 0xff_ffff, 0x100_0010, 0x7fff_ffff, 0xffff_fff0, 0x10];
    for (i, ts) in clock.into_iter().enumerate() {
        let body: Vec<u8> = (0..[10, 300, 70_000, 4096, 1, 9000, 200_000][i]).map(|n| (n * 7 + i) as u8).collect();
        f.extend(tag(9, ts, &body));
        f.extend(tag(8, ts, &body[..body.len().min(400)]));
    }
    f
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

/// Open the connecting side as soon as the listening side is there.
fn retry<T>(mut open: impl FnMut() -> fffmpeg_core::Result<T>) -> T {
    for _ in 0..1000 {
        match open() {
            Ok(v) => return v,
            Err(fffmpeg_core::Error::Io(e)) if e.kind() == std::io::ErrorKind::ConnectionRefused => {
                std::thread::sleep(Duration::from_millis(10))
            }
            Err(e) => panic!("{e}"),
        }
    }
    panic!("nobody listens");
}

#[test]
fn flv_arrives_unchanged_in_both_directions() {
    fffmpeg_net::register_protocols();
    let file = flv();
    for listener_receives in [true, false] {
        let url = format!("rtmp://127.0.0.1:{}/app/name", free_port());
        let listen = opts(&[("listen", "1"), ("timeout", "30")]);
        let (send_opts, recv_opts) = match listener_receives {
            true => (Options::new(), listen),
            false => (listen, Options::new()),
        };
        let (u, f) = (url.clone(), file.clone());
        let sender = std::thread::spawn(move || {
            let mut out = retry(|| Output::create_with(&u, &send_opts));
            for part in f.chunks(5000) {
                out.write(part).unwrap();
            }
        });
        let got = retry(|| Input::open_with(&url, &recv_opts)).read_to_end().unwrap();
        sender.join().unwrap();
        assert!(got == file, "listener receives: {listener_receives}, {} of {} bytes", got.len(), file.len());
    }
}

/// The server's side of a dialogue: handshake, then answers to commands by name.
struct Peer {
    s: TcpStream,
    r: ChunkReader,
    w: ChunkWriter,
    buf: Vec<u8>,
}

impl Peer {
    fn accept(l: &TcpListener) -> Peer {
        let (mut s, _) = l.accept().unwrap();
        s.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
        let mut c = [0u8; 1537];
        s.read_exact(&mut c).unwrap();
        assert_eq!(c[0], 3);
        assert_eq!(c[5..9], [0; 4], "the plain handshake");
        let mut a = vec![3u8];
        a.extend_from_slice(&[0x55; 1536]);
        a.extend_from_slice(&c[1..]);
        s.write_all(&a).unwrap();
        let mut c2 = [0u8; 1536];
        s.read_exact(&mut c2).unwrap();
        assert!(c2 == [0x55; 1536], "C2 repeats S1");
        Peer { s, r: ChunkReader::new(), w: ChunkWriter::new(), buf: Vec::new() }
    }
    fn message(&mut self) -> Option<Message> {
        loop {
            let (n, m) = self.r.read(&self.buf).unwrap();
            self.buf.drain(..n);
            if m.is_some() {
                return m;
            }
            let mut b = [0u8; 4096];
            match self.s.read(&mut b) {
                Ok(0) | Err(_) => return None,
                Ok(n) => self.buf.extend_from_slice(&b[..n]),
            }
        }
    }
    /// The next command: name, id, arguments.
    fn command(&mut self) -> Vec<Amf> {
        loop {
            let m = self.message().expect("a command");
            if m.kind == 20 {
                return amf::decode(&m.body);
            }
        }
    }
    fn send(&mut self, kind: u8, body: &[u8]) {
        let mut out = Vec::new();
        self.w.write(&mut out, 3, kind, 0, 0, body);
        self.s.write_all(&out).unwrap();
    }
    fn answer(&mut self, name: &str, id: f64, info: Amf) {
        self.send(20, &amf::encode(&[Amf::str(name), Amf::Number(id), Amf::Null, info]));
    }
}

fn info(level: &str, code: &str, description: &str) -> Amf {
    Amf::Object(vec![
        ("level".into(), Amf::str(level)),
        ("code".into(), Amf::str(code)),
        ("description".into(), Amf::str(description)),
    ])
}

#[test]
fn the_publishing_dialogue() {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("rtmp://127.0.0.1:{}/live2/dummy?x=1", l.local_addr().unwrap().port());
    let server = std::thread::spawn(move || {
        let mut p = Peer::accept(&l);
        let c = p.command();
        assert_eq!(c[0], Amf::str("connect"));
        assert_eq!(c[2].get("app"), Some(&Amf::str("live2")));
        assert_eq!(c[2].get("type"), Some(&Amf::str("nonprivate")));
        assert!(c[2].get("tcUrl").and_then(Amf::as_str).unwrap().ends_with("/live2"));
        assert!(c[2].get("fourCcList").is_some());
        // a ping in between has to be answered
        p.send(4, &[0, 6, 1, 2, 3, 4]);
        p.answer("_result", 1.0, info("status", "NetConnection.Connect.Success", ""));
        for name in ["releaseStream", "FCPublish"] {
            let c = p.command();
            assert_eq!((&c[0], &c[3]), (&Amf::str(name), &Amf::str("dummy?x=1")));
        }
        let c = p.command();
        assert_eq!(c[0], Amf::str("createStream"));
        // an error for releaseStream means nothing
        p.answer("_error", 2.0, info("error", "NetStream.Failed", "no such stream"));
        p.answer("_result", c[1].as_f64().unwrap(), Amf::Number(7.0));
        let c = p.command();
        assert_eq!((&c[0], &c[3], &c[4]), (&Amf::str("publish"), &Amf::str("dummy?x=1"), &Amf::str("live")));
        p.answer("onStatus", 0.0, info("status", "NetStream.Publish.Start", ""));
        let mut seen = Vec::new();
        while let Some(m) = p.message() {
            match m.kind {
                20 => seen.push(amf::decode(&m.body)[0].as_str().unwrap().to_string()),
                4 => assert_eq!(m.body, [0, 7, 1, 2, 3, 4]),
                k => {
                    assert_eq!(m.stream, 7);
                    seen.push(format!("{k}@{}", m.ts));
                    if k == 18 {
                        assert_eq!(amf::decode(&m.body)[0], Amf::str("@setDataFrame"));
                    }
                }
            }
        }
        seen
    });
    let mut out = fffmpeg_net::rtmp::open_output(&url, &opts(&[("rtmp_enhanced_codecs", "hvc1")])).unwrap();
    let mut f = b"FLV\x01\x05\0\0\0\x09\0\0\0\0".to_vec();
    f.extend(tag(18, 0, &amf::encode(&[Amf::str("onMetaData"), Amf::EcmaArray(vec![])])));
    f.extend(tag(9, 10, &[0x17, 0]));
    f.extend(tag(8, 20, &[0xaf, 1]));
    out.write(&f).unwrap();
    drop(out);
    assert_eq!(server.join().unwrap(), ["18@0", "9@10", "8@20", "FCUnpublish", "deleteStream"]);
}

/// What `open_output` says when the server does `act` behind the handshake.
fn error_of(act: impl FnOnce(&mut Peer) + Send + 'static) -> String {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("rtmp://127.0.0.1:{}/app/SECRET", l.local_addr().unwrap().port());
    let server = std::thread::spawn(move || {
        let mut p = Peer::accept(&l);
        p.command();
        act(&mut p);
    });
    let e = fffmpeg_net::rtmp::open_output(&url, &opts(&[("rw_timeout", "5000000")])).err().expect("an error");
    server.join().unwrap();
    let e = e.to_string();
    assert!(!e.contains("SECRET"), "the key is in the message: {e}");
    e
}

#[test]
fn refusals() {
    let e = error_of(|p| p.answer("_error", 1.0, info("error", "NetConnection.Connect.InvalidApp", "no such app")));
    assert!(e.contains("InvalidApp") && e.contains("no such app"), "{e}");
    let e = error_of(|_| {});
    assert!(e.contains("closed the connection"), "{e}");
    let e = error_of(|p| {
        p.answer("_result", 1.0, info("status", "NetConnection.Connect.Success", ""));
        for _ in 0..3 {
            p.command();
        }
        p.answer("_result", 4.0, Amf::Number(1.0));
        p.command();
        p.answer("onStatus", 0.0, info("error", "NetStream.Publish.BadName", "Already publishing"));
    });
    assert!(e.contains("BadName") && e.contains("Already publishing"), "{e}");
    // noise instead of an answer
    let e = error_of(|p| {
        let _ = p.s.write_all(&[0xff; 4000]);
        std::thread::sleep(Duration::from_millis(200));
    });
    assert!(e.contains("RTMP") || e.contains("closed"), "{e}");
}

/// The server refuses twice, as Adobe Media Server does, and lets the right answer in.
#[test]
fn user_name_and_password() {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = l.local_addr().unwrap().port();
    let server = std::thread::spawn(move || {
        let refuse = |text: &str| {
            let mut p = Peer::accept(&l);
            let app = p.command()[2].get("app").and_then(Amf::as_str).unwrap().to_string();
            p.answer("_error", 1.0, info("error", "NetConnection.Connect.Rejected", text));
            app
        };
        let first = refuse("[ AccessManager.Reject ] : [ code=403 need auth; authmod=adobe ] : ");
        let second = refuse(
            "[ AccessManager.Reject ] : [ authmod=adobe ] : ?reason=needauth&user=joe&salt=c2FsdA==&challenge=Y2hhbA==&opaque=b3Bh",
        );
        let mut p = Peer::accept(&l);
        let c = p.command();
        let third = c[2].get("app").and_then(Amf::as_str).unwrap().to_string();
        assert!(c[2].get("tcUrl").and_then(Amf::as_str).unwrap().ends_with(third.split_once('?').unwrap().1));
        p.answer("_result", 1.0, info("status", "NetConnection.Connect.Success", ""));
        for _ in 0..3 {
            p.command();
        }
        p.answer("_result", 4.0, Amf::Number(1.0));
        p.command();
        p.answer("onStatus", 0.0, info("status", "NetStream.Publish.Start", ""));
        while p.message().is_some() {}
        // the next client has the wrong password
        refuse("[ AccessManager.Reject ] : [ authmod=adobe ] : ?reason=authfailed");
        [first, second, third]
    });
    let url = format!("rtmp://joe:s3cret@127.0.0.1:{port}/app/KEY1");
    let limit = opts(&[("rw_timeout", "5000000")]);
    drop(fffmpeg_net::rtmp::open_output(&url, &limit).unwrap());
    let e = fffmpeg_net::rtmp::open_output(&url, &limit).err().expect("an error").to_string();
    assert!(e.contains("wrong user name or password"), "{e}");
    assert!(!e.contains("s3cret") && !e.contains("KEY1"), "{e}");
    let [first, second, third] = server.join().unwrap();
    assert_eq!((first.as_str(), second.as_str()), ("app", "app?authmod=adobe&user=joe"));
    assert!(third.starts_with("app?authmod=adobe&user=joe&challenge=") && third.ends_with("&opaque=b3Bh"), "{third}");
}
