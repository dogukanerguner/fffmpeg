//! RTSP, RTP and Icecast against scripted peers in the same process, and against ourselves.
#![cfg(feature = "sockets")]
#[path = "common/ports.rs"]
mod ports;

use fffmpeg_core::{
    CodecId, CodecParameters, Demuxer, Error, Input, Metadata, Options, Output, Packet, Rational, Result, Stream,
};
use fffmpeg_net::rtsp::{join_descriptions, rtp_muxer, rtsp_muxer};
use ports::free_port;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream, UdpSocket};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Instead of a parser for the headers.
fn describe(p: &mut CodecParameters) {
    if !p.extradata.is_empty() {
        (p.width, p.height, p.frame_rate) = (64, 48, Rational::new(25, 1));
    }
}

fn open(url: &str, pairs: &[(&str, &str)]) -> Result<Box<dyn Demuxer>> {
    let mut o = Options::new();
    pairs.iter().for_each(|(k, v)| o.set(*k, *v));
    fffmpeg_net::rtsp::open(Input::null(url), &o, describe)
}

fn all(d: &mut dyn Demuxer) -> Vec<Packet> {
    let mut out = Vec::new();
    loop {
        match d.read_packet() {
            Ok(p) => out.push(p),
            Err(Error::Eof) => return out,
            Err(e) => panic!("{e}"),
        }
    }
}

const SDP: &str = "v=0\r\ns=Yard\r\na=control:*\r\nm=video 0 RTP/AVP 96\r\na=rtpmap:96 H264/90000\r\n\
    a=fmtp:96 packetization-mode=1;sprop-parameter-sets=Z0I=,aM4=\r\na=control:track0\r\n\
    m=application 0 RTP/AVP 107\r\na=rtpmap:107 vnd.onvif.metadata/90000\r\na=control:track9\r\n\
    m=audio 0 RTP/AVP 0\r\na=control:track1\r\n";

struct Request {
    method: String,
    uri: String,
    head: String,
}

impl Request {
    fn header(&self, name: &str) -> &str {
        let line = |l: &&str| l.split_once(':').is_some_and(|(k, _)| k.eq_ignore_ascii_case(name));
        self.head.lines().skip(1).find(line).map_or("", |l| l.split_once(':').unwrap().1.trim())
    }
}

struct Peer {
    s: TcpStream,
    asked: Vec<String>,
    /// First bytes of the interleaved packets of the client.
    reports: usize,
}

impl Peer {
    fn accept(l: &TcpListener) -> Peer {
        let s = l.accept().unwrap().0;
        s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
        Peer { s, asked: Vec::new(), reports: 0 }
    }

    /// The next request; `None`: the client has gone.
    fn next(&mut self) -> Option<Request> {
        let mut b = Vec::new();
        let mut c = [0];
        while !b.ends_with(b"\r\n\r\n") {
            if !matches!(self.s.read(&mut c), Ok(1)) {
                return None;
            }
            b.push(c[0]);
            if b == b"$" {
                let mut h = [0; 3];
                self.s.read_exact(&mut h).ok()?;
                let mut data = vec![0; u16::from_be_bytes([h[1], h[2]]) as usize];
                self.s.read_exact(&mut data).ok()?;
                self.reports += 1;
                b.clear();
            }
        }
        let head = String::from_utf8(b).unwrap();
        let mut w = head.split(' ');
        let (method, uri) = (w.next().unwrap().to_string(), w.next().unwrap().to_string());
        self.asked.push(method.clone());
        Some(Request { method, uri, head })
    }

    fn answer(&mut self, r: &Request, status: &str, headers: &str, body: &str) {
        let cseq = r.header("CSeq");
        let n = body.len();
        write!(self.s, "RTSP/1.0 {status}\r\nCSeq: {cseq}\r\n{headers}Content-Length: {n}\r\n\r\n{body}").unwrap();
    }

    /// Everything up to and including PLAY. Returns the client's UDP ports.
    fn until_play(&mut self, info: &str) -> Vec<u16> {
        let mut ports = Vec::new();
        loop {
            let r = self.next().expect("a request");
            match r.method.as_str() {
                "OPTIONS" => self.answer(&r, "200 OK", "Public: DESCRIBE, GET_PARAMETER\r\n", ""),
                "DESCRIBE" => self.answer(&r, "200 OK", &format!("Content-Base: {}/\r\n", r.uri), SDP),
                "SETUP" => {
                    assert!(!r.uri.ends_with("track9"));
                    let t = r.header("Transport").to_string();
                    if let Some((_, p)) = t.split_once("client_port=") {
                        ports.push(p.split('-').next().unwrap().parse().unwrap());
                    }
                    self.answer(&r, "200 OK", &format!("Transport: {t}\r\nSession: 7;timeout=2\r\n"), "");
                }
                "PLAY" => {
                    assert_eq!(r.header("Session"), "7");
                    self.answer(&r, "200 OK", info, "");
                    return ports;
                }
                m => panic!("{m}"),
            }
        }
    }

    fn data(&mut self, channel: u8, b: &[u8]) {
        let mut m = vec![b'$', channel, (b.len() >> 8) as u8, b.len() as u8];
        m.extend_from_slice(b);
        self.s.write_all(&m).unwrap();
    }
}

fn server<T: Send + 'static>(f: impl FnOnce(TcpListener, u16) -> T + Send + 'static) -> (u16, JoinHandle<T>) {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = l.local_addr().unwrap().port();
    (port, std::thread::spawn(move || f(l, port)))
}

fn rtp(kind: u8, seq: u16, time: u32, data: &[u8]) -> Vec<u8> {
    let mut b = vec![0x80, kind | 0x80, (seq >> 8) as u8, seq as u8];
    b.extend_from_slice(&time.to_be_bytes());
    b.extend_from_slice(&[0, 0, 0, kind + 1]);
    b.extend_from_slice(data);
    b
}

fn sender_report(kind: u8, ntp: u64, time: u32) -> Vec<u8> {
    let mut b = vec![0x80, 200, 0, 6, 0, 0, 0, kind + 1];
    b.extend_from_slice(&ntp.to_be_bytes());
    b.extend_from_slice(&time.to_be_bytes());
    b.extend_from_slice(&[0; 8]);
    b
}

/// Interleaved, with times that wrap around, the parameter sets of the description, and the
/// clocks of the sender's reports.
#[test]
fn interleaved() {
    let (port, t) = server(|l, _| {
        let mut p = Peer::accept(&l);
        p.until_play("RTP-Info: url=track0;seq=65535;rtptime=4294965496,url=track1;seq=5;rtptime=1000\r\n");
        // 0 of the pictures is at 10 s, 0 of the sound 100 ms later
        p.data(0, &rtp(96, 65535, 4294965496, &[0x65, 1]));
        p.data(1, &sender_report(96, 10 << 32, 4294965496));
        p.data(3, &sender_report(0, (10 << 32) + (1 << 32) / 10, 1000));
        p.data(2, &rtp(0, 5, 1000, &[1; 160]));
        p.data(0, &rtp(96, 0, 1800, &[0x41, 2]));
        p.data(2, &rtp(0, 6, 1160, &[2; 160]));
        // another payload type, another channel, broken packets: nothing of it counts
        p.data(2, &rtp(13, 7, 1320, &[9]));
        p.data(8, &rtp(0, 7, 1320, &[9]));
        p.data(0, &[1, 2, 3]);
        p.data(0, &rtp(96, 1, 5400, &[0x67, 7]));
        p.data(0, &rtp(96, 2, 5400, &[0x65, 3]));
    });
    let mut d = open(&format!("rtsp://127.0.0.1:{port}/yard"), &[("rtsp_transport", "tcp")]).unwrap();
    assert_eq!(d.metadata().get("title"), Some("Yard"));
    assert_eq!((d.streams().len(), d.streams()[0].params.width, d.streams()[1].params.sample_rate), (2, 64, 8000));
    let got = all(&mut *d);
    t.join().unwrap();
    let of = |i| got.iter().filter(move |p| p.stream_index == i).map(|p| (p.pts.unwrap(), p.key, &p.data[..]));
    let sets = [0, 0, 0, 1, 0x67, 0x42, 0, 0, 0, 1, 0x68, 0xce, 0, 0, 0, 1, 0x65, 1];
    let own = [0, 0, 0, 1, 0x67, 7, 0, 0, 0, 1, 0x65, 3];
    let want: [(i64, bool, &[u8]); 3] = [(0, true, &sets), (3600, false, &[0, 0, 0, 1, 0x41, 2]), (7200, true, &own)];
    assert_eq!(of(0).collect::<Vec<_>>(), want);
    assert_eq!(of(1).map(|p| (p.0, p.2.len())).collect::<Vec<_>>(), [(800, 160), (960, 160)]);
}

/// Datagrams that are swapped, missing, doubled or from somebody else.
#[test]
fn datagrams() {
    let (port, t) = server(|l, _| {
        let mut p = Peer::accept(&l);
        let ports = p.until_play("");
        let s = UdpSocket::bind("127.0.0.1:0").unwrap();
        for n in [0u16, 2, 1, 1, 3, 5, 6, 7] {
            s.send_to(
                &rtp(96, n, n as u32 * 3600, &[if n == 0 { 0x65 } else { 0x41 }, n as u8]),
                ("127.0.0.1", ports[0]),
            )
            .unwrap();
        }
        s.send_to(b"no RTP at all", ("127.0.0.1", ports[0])).unwrap();
        s.send_to(&rtp(0, 1, 0, &[1; 160]), ("127.0.0.1", ports[1])).unwrap();
        // the client says every now and then that it is there, until we go
        while p.asked.iter().filter(|m| *m == "GET_PARAMETER").count() < 2 {
            let r = p.next().unwrap();
            p.answer(&r, "200 OK", "", "");
        }
    });
    let mut d = open(&format!("rtsp://127.0.0.1:{port}/yard"), &[("max_delay", "50000")]).unwrap();
    let got = all(&mut *d);
    t.join().unwrap();
    let times: Vec<i64> = got.iter().filter(|p| p.stream_index == 0).map(|p| p.pts.unwrap() / 3600).collect();
    assert_eq!(times, [0, 1, 2, 3, 5, 6, 7]);
    assert_eq!(got.iter().filter(|p| p.stream_index == 1).count(), 1);
}

/// A server without UDP: once more, through the connection. At the end a goodbye.
#[test]
fn no_udp() {
    let (port, t) = server(|l, _| {
        let mut p = Peer::accept(&l);
        loop {
            let r = p.next().unwrap();
            match r.method.as_str() {
                "SETUP" => {
                    p.answer(&r, "461 Unsupported Transport", "", "");
                    break;
                }
                "DESCRIBE" => p.answer(&r, "200 OK", "", SDP),
                _ => p.answer(&r, "200 OK", "", ""),
            }
        }
        let mut p = Peer::accept(&l);
        p.until_play("");
        for n in 0..200u16 {
            p.data(0, &rtp(96, n, n as u32 * 3600, &[0x65, n as u8]));
        }
        while let Some(r) = p.next() {
            if r.method == "TEARDOWN" {
                assert_eq!(r.header("Session"), "7");
                return true;
            }
        }
        false
    });
    let mut d = open(&format!("rtsp://127.0.0.1:{port}/yard"), &[]).unwrap();
    assert!(d.read_packet().unwrap().key);
    drop(d);
    assert!(t.join().unwrap(), "no TEARDOWN");
}

/// The password goes to the server it is for, and only when asked for.
#[test]
fn passwords() {
    let other = TcpListener::bind("127.0.0.1:0").unwrap();
    let there = other.local_addr().unwrap().port();
    let (port, t) = server(move |l, _| {
        let mut p = Peer::accept(&l);
        let r = p.next().unwrap();
        p.answer(&r, "200 OK", "", "");
        let r = p.next().unwrap();
        assert_eq!((r.header("Authorization"), r.uri.contains('@')), ("", false));
        let ask = "WWW-Authenticate: Digest realm=\"r\", nonce=\"n\"\r\nWWW-Authenticate: Basic realm=\"r\"\r\n";
        p.answer(&r, "401 Unauthorized", ask, "");
        let r = p.next().unwrap();
        let given = r.header("Authorization").to_string();
        p.answer(&r, "302 Moved", &format!("Location: rtsp://127.0.0.1:{there}/other\r\n"), "");
        let mut p = Peer::accept(&other);
        let r = p.next().unwrap();
        p.answer(&r, "200 OK", "", "");
        let r = p.next().unwrap();
        assert_eq!(r.header("Authorization"), "");
        p.answer(&r, "401 Unauthorized", ask, "");
        given
    });
    let e = open(&format!("rtsp://me:wordofmouth@127.0.0.1:{port}/yard"), &[]).err().unwrap().to_string();
    assert!(e.contains("asks for a user name") && !e.contains("wordofmouth"), "{e}");
    let given = t.join().unwrap();
    // md5(md5("me:r:wordofmouth"):n:md5("DESCRIBE:<uri>")) is checked in the unit test
    assert!(given.starts_with("Digest username=\"me\", realm=\"r\", nonce=\"n\", uri=\"rtsp://127.0.0.1:"), "{given}");
}

/// A server that stops talking.
#[test]
fn silence() {
    let (port, t) = server(|l, _| {
        let mut p = Peer::accept(&l);
        p.until_play("");
        p.data(0, &rtp(96, 1, 0, &[0x65, 1]));
        // until the client gives up
        while p.next().is_some() {}
    });
    let start = Instant::now();
    let url = format!("rtsp://127.0.0.1:{port}/yard");
    let mut d = open(&url, &[("rtsp_transport", "tcp"), ("timeout", "700000")]).unwrap();
    d.read_packet().unwrap();
    let e = d.read_packet().unwrap_err().to_string();
    assert!(e.contains("timed out") && start.elapsed() < Duration::from_secs(5), "{e}");
    drop(d);
    t.join().unwrap();
}

/// A picture stream and a sound stream, for the muxers.
fn sources() -> Vec<Stream> {
    let mut v = CodecParameters::new(CodecId::H264);
    v.extradata = vec![0, 0, 0, 1, 0x67, 0x42, 0, 0, 0, 1, 0x68, 0xce];
    let mut a = CodecParameters::new(CodecId::PcmMulaw);
    (a.sample_rate, a.channels) = (8000, 1);
    vec![Stream::new(0, v, Rational::new(1, 25)), Stream::new(1, a, Rational::new(1, 1000))]
}

/// A quarter of a second: pictures (large ones first), and sound of 40 ms with each.
fn packets(from: i64) -> Vec<Packet> {
    let make = |stream_index, data, pts, tb| Packet {
        stream_index,
        data,
        pts: Some(pts),
        dts: Some(pts),
        time_base: Rational::new(1, tb),
        key: pts == from || stream_index == 1,
        ..Default::default()
    };
    let picture = |i: i64| {
        let mut p = vec![0, 0, 0, 1, if i == from { 0x65 } else { 0x41 }];
        p.resize(if i == from { 5000 } else { 900 }, 1 + i as u8);
        p
    };
    (from..from + 6).flat_map(|i| [make(0, picture(i), i, 25), make(1, vec![i as u8; 320], i * 40, 1000)]).collect()
}

fn options(pairs: &[(&str, &str)]) -> Options {
    let mut o = Options::new();
    pairs.iter().for_each(|(k, v)| o.set(*k, *v));
    o
}

/// What `packets` has to look like on the other side.
fn check(got: &[Packet], from: i64) {
    let of = |i: usize| got.iter().filter(|p| p.stream_index == i).collect::<Vec<_>>();
    let (v, a) = (of(0), of(1));
    assert_eq!((v.len(), a.len()), (6, 6));
    let zero = v[0].pts.unwrap();
    for (i, p) in v.iter().enumerate() {
        assert_eq!(p.pts.unwrap() - zero, i as i64 * 3600);
        // (with the parameter sets in front of the first one)
        assert_eq!(p.data.len(), if i == 0 { 5012 } else { 900 });
        assert_eq!(p.data.last(), Some(&(1 + from as u8 + i as u8)));
    }
    // sound and picture together: 8 samples are 1 ms
    for (i, p) in a.iter().enumerate() {
        let off = p.pts.unwrap() * 90 / 8 - (zero + i as i64 * 3600);
        assert!(off.abs() < 90 * 2, "sound {i} is off by {} ms", off / 90);
        assert_eq!(p.data, [from as u8 + i as u8; 320]);
    }
}

/// From our sender to our listening side.
#[test]
fn publish_and_listen() {
    for transport in ["udp", "tcp"] {
        let port = free_port();
        let url = format!("rtsp://127.0.0.1:{port}/live");
        let there = url.clone();
        let t = std::thread::spawn(move || {
            let mut d = open(&there, &[("listen_timeout", "20"), ("timeout", "20000000")]).unwrap();
            let title = d.metadata().get("title").map(str::to_string);
            (title, all(&mut *d))
        });
        let o = options(&[("rtsp_transport", transport)]);
        let mut meta = Metadata::new();
        meta.set("title", "Test");
        let start = Instant::now();
        let mut m = loop {
            let mut m = rtsp_muxer(Output::null(&url), &o).unwrap();
            match m.write_header(&sources(), &meta) {
                Ok(()) => break m,
                Err(e) => assert!(start.elapsed() < Duration::from_secs(20), "{e}"),
            }
            std::thread::sleep(Duration::from_millis(10));
        };
        assert_eq!((m.time_base(0), m.time_base(1)), (Some(Rational::new(1, 90_000)), Some(Rational::new(1, 8000))));
        for p in packets(3) {
            m.write_packet(&p).unwrap();
        }
        // (over UDP the goodbye of the connection may be faster than the last packet)
        std::thread::sleep(Duration::from_millis(300));
        m.write_trailer().unwrap();
        let (title, got) = t.join().unwrap();
        assert_eq!(title.as_deref(), Some("Test"));
        check(&got, 3);
    }
}

/// A listening input with a password: only who knows it gets in, and the others do not end it.
#[test]
fn listen_with_a_password() {
    let port = free_port();
    let there = format!("rtsp://me:dummypassword@127.0.0.1:{port}/live");
    let t = std::thread::spawn({
        let url = there.clone();
        move || all(&mut *open(&url, &[("listen_timeout", "30"), ("timeout", "20000000")]).unwrap())
    });
    let o = options(&[("rtsp_transport", "tcp")]);
    let start = Instant::now();
    let begin = |login: &str| loop {
        let mut m = rtsp_muxer(Output::null(&format!("rtsp://{login}127.0.0.1:{port}/live")), &o).unwrap();
        match m.write_header(&sources(), &Metadata::new()) {
            Ok(()) => return Ok(m),
            Err(e) if e.to_string().contains("password") => return Err(e.to_string()),
            Err(e) => assert!(start.elapsed() < Duration::from_secs(20), "{e}"),
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    assert!(begin("").err().unwrap().contains("asks for"));
    let e = begin("me:guessedpassword@").err().unwrap();
    assert!(e.contains("refuses") && !e.contains("guessedpassword"), "{e}");
    let mut m = begin("me:dummypassword@").unwrap();
    for p in packets(3) {
        m.write_packet(&p).unwrap();
    }
    m.write_trailer().unwrap();
    check(&t.join().unwrap(), 3);
}

/// An output that serves players: several at once, one that comes later, with a password.
#[test]
fn serve_players() {
    let port = free_port();
    let o = options(&[("rtsp_flags", "listen"), ("listen_timeout", "30")]);
    let url = format!("rtsp://me:dummypassword@127.0.0.1:{port}/live");
    let mut m = rtsp_muxer(Output::null(&url), &o).unwrap();
    let play = |transport: &'static str, url: String| {
        std::thread::spawn(move || {
            let start = Instant::now();
            loop {
                match open(&url, &[("rtsp_transport", transport), ("timeout", "20000000")]) {
                    Ok(mut d) => {
                        let title = d.metadata().get("title").map(str::to_string);
                        return Ok((title, all(&mut *d)));
                    }
                    Err(e) if !e.to_string().contains("onnection") => return Err(e.to_string()),
                    Err(e) => assert!(start.elapsed() < Duration::from_secs(20), "{e}"),
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        })
    };
    let first = play("tcp", url.clone());
    let mut meta = Metadata::new();
    meta.set("title", "Test");
    m.write_header(&sources(), &meta).unwrap();
    // nobody else gets in, and nothing else is there
    let e = play("tcp", format!("rtsp://127.0.0.1:{port}/live")).join().unwrap().unwrap_err();
    assert!(e.contains("asks for"), "{e}");
    let e = play("tcp", format!("rtsp://me:dummypassword@127.0.0.1:{port}/other")).join().unwrap().unwrap_err();
    assert!(e.contains("404"), "{e}");
    let more = [play("udp", url.clone()), play("udp+tcp", url.clone())];
    std::thread::sleep(Duration::from_millis(700));
    // (each group of pictures begins with a key picture)
    let mut group = |from: i64| {
        for p in packets(from) {
            m.write_packet(&p).unwrap();
            std::thread::sleep(Duration::from_millis(3));
        }
    };
    group(3);
    let late = play("tcp", url.clone());
    std::thread::sleep(Duration::from_millis(700));
    group(9);
    m.write_trailer().unwrap();
    drop(m);
    let (title, got) = first.join().unwrap().unwrap();
    assert_eq!(title.as_deref(), Some("Test"));
    let split = |got: Vec<Packet>| -> (Vec<Packet>, Vec<Packet>) {
        let mut seen = [0; 2];
        got.into_iter().partition(|p| {
            seen[p.stream_index] += 1;
            seen[p.stream_index] <= 6
        })
    };
    for got in [got].into_iter().chain(more.into_iter().map(|t| t.join().unwrap().unwrap().1)) {
        let (a, b) = split(got);
        check(&a, 3);
        check(&b, 9);
    }
    check(&late.join().unwrap().unwrap().1, 9);
    // the port is free again
    TcpListener::bind(("127.0.0.1", port)).unwrap();
}

/// Players that receive by multicast get one and the same stream; others may come, too.
#[test]
fn serve_a_group() {
    let port = free_port();
    let o = options(&[
        ("rtsp_flags", "listen"),
        ("listen_timeout", "30"),
        ("rtsp_transport", "udp_multicast+tcp"),
        ("ttl", "0"),
    ]);
    let url = format!("rtsp://127.0.0.1:{port}/live");
    let mut m = rtsp_muxer(Output::null(&url), &o).unwrap();
    let play = |transport: &'static str| {
        let url = url.clone();
        std::thread::spawn(move || {
            let start = Instant::now();
            loop {
                match open(&url, &[("rtsp_transport", transport), ("timeout", "20000000")]) {
                    Ok(mut d) => return all(&mut *d),
                    Err(e) => assert!(
                        e.to_string().contains("onnection") && start.elapsed() < Duration::from_secs(20),
                        "{transport}: {e}"
                    ),
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        })
    };
    let first = play("udp_multicast");
    m.write_header(&sources(), &Metadata::new()).unwrap();
    let more = [play("udp_multicast"), play("tcp")];
    std::thread::sleep(Duration::from_millis(1000));
    for p in packets(3) {
        m.write_packet(&p).unwrap();
        std::thread::sleep(Duration::from_millis(3));
    }
    m.write_trailer().unwrap();
    for p in [first].into_iter().chain(more) {
        check(&p.join().unwrap(), 3);
    }
    let bad = |pairs: &[(&str, &str)]| rtsp_muxer(Output::null(&url), &options(pairs)).err().map(|e| e.to_string());
    let base = [("rtsp_flags", "listen"), ("rtsp_transport", "udp_multicast")];
    for wrong in [("multicast_address", "10.0.0.1"), ("ttl", "256"), ("localaddr", "x")] {
        assert!(bad(&[base[0], base[1], wrong]).is_some_and(|e| e.contains(wrong.0)), "{wrong:?}");
    }
    assert!(bad(&base[1..]).is_some());
}

/// A server that wants no UDP and a password, and what it is told.
#[test]
fn publish_to_a_server() {
    let (port, t) = server(|l, _| {
        let mut p = Peer::accept(&l);
        let r = p.next().unwrap();
        p.answer(&r, "200 OK", "Public: ANNOUNCE\r\n", "");
        // (the body stays unread until the length is known)
        let body = |p: &mut Peer, r: &Request| {
            let mut b = vec![0; r.header("Content-Length").parse().unwrap()];
            p.s.read_exact(&mut b).unwrap();
            String::from_utf8(b).unwrap()
        };
        let r = p.next().unwrap();
        assert_eq!((r.method.as_str(), r.header("Content-Type")), ("ANNOUNCE", "application/sdp"));
        body(&mut p, &r);
        p.answer(&r, "401 Unauthorized", "WWW-Authenticate: Digest realm=r, nonce=n, algorithm=SHA-256\r\n", "");
        let r = p.next().unwrap();
        assert!(r.header("Authorization").contains("algorithm=SHA-256"));
        let sdp = body(&mut p, &r);
        p.answer(&r, "200 OK", "", "");
        let r = p.next().unwrap();
        assert!(r.header("Transport").contains("client_port=") && r.uri.ends_with("/live/streamid=0"), "{}", r.head);
        p.answer(&r, "461 Unsupported Transport", "", "");
        let mut p = Peer::accept(&l);
        let mut asked = Vec::new();
        while let Some(r) = p.next() {
            if r.method == "ANNOUNCE" {
                body(&mut p, &r);
            }
            asked.push(r.method.clone());
            let t = r.header("Transport");
            assert!(t.is_empty() || t.contains("/TCP;unicast;interleaved=") && t.contains("mode=record"), "{t}");
            p.answer(&r, "200 OK", &format!("Session: 5\r\nTransport: {t}\r\n"), "");
        }
        (sdp, asked, p.reports)
    });
    let url = format!("rtsp://me:dummypassword@127.0.0.1:{port}/live");
    let mut m = rtsp_muxer(Output::null(&url), &Options::new()).unwrap();
    m.write_header(&sources(), &Metadata::new()).unwrap();
    for p in packets(0) {
        m.write_packet(&p).unwrap();
    }
    m.write_trailer().unwrap();
    let (sdp, asked, frames) = t.join().unwrap();
    assert!(sdp.contains("m=video 0 RTP/AVP 96\r\n") && sdp.contains("m=audio 0 RTP/AVP 0\r\n"), "{sdp}");
    assert_eq!(asked, ["OPTIONS", "ANNOUNCE", "SETUP", "SETUP", "RECORD", "TEARDOWN"]);
    // two reports; the headers, the first picture in four packets, five more; six of sound
    assert_eq!(frames, 2 + 1 + 4 + 5 + 6);
}

/// `rtp://`, one output per stream, and the description of both as the input.
#[test]
fn description() {
    let ports = [free_port(), free_port(), free_port(), free_port()];
    let o = options(&[("rtpflags", "send_bye")]);
    let mut muxers = Vec::new();
    for (i, mut s) in sources().into_iter().enumerate() {
        s.index = 0;
        let url = format!("rtp://127.0.0.1:{}?rtcpport={}", ports[i * 2], ports[i * 2 + 1]);
        let mut m = rtp_muxer(Output::null(&url), &o).unwrap();
        assert!(m.write_header(&sources(), &Metadata::new()).is_err(), "two streams");
        m.write_header(&[s], &Metadata::new()).unwrap();
        muxers.push(m);
    }
    let text = join_descriptions(&muxers.iter().map(|m| m.description().unwrap()).collect::<Vec<_>>());
    assert!(text.contains(&format!("m=video {} RTP/AVP 96\r\nc=IN IP4 127.0.0.1\r\n", ports[0])), "{text}");
    let t = std::thread::spawn(move || {
        let input = Input::from_memory(text.into_bytes(), "x.sdp");
        let mut d = fffmpeg_net::rtsp::open_sdp(input, &options(&[("listen_timeout", "20")]), describe).unwrap();
        all(&mut *d)
    });
    // until the sockets are there
    std::thread::sleep(Duration::from_millis(100));
    while std::net::UdpSocket::bind(("127.0.0.1", ports[3])).is_ok() {
        std::thread::sleep(Duration::from_millis(10));
    }
    std::thread::sleep(Duration::from_millis(100));
    for p in packets(0) {
        muxers[p.stream_index].write_packet(&p).unwrap();
        std::thread::sleep(Duration::from_millis(2));
    }
    muxers.iter_mut().for_each(|m| m.write_trailer().unwrap());
    check(&t.join().unwrap(), 0);
}

/// Everything through an HTTP connection, or two.
#[test]
fn tunnel() {
    let (port, t) = server(|l, _| {
        let head = |s: &mut TcpStream| {
            let (mut b, mut c) = (Vec::new(), [0]);
            while !b.ends_with(b"\r\n\r\n") {
                s.read_exact(&mut c).unwrap();
                b.push(c[0]);
            }
            String::from_utf8(b).unwrap()
        };
        let cookie = |h: &str| h.lines().find_map(|l| l.strip_prefix("x-sessioncookie: ").map(str::to_string));
        let (mut get, _) = l.accept().unwrap();
        let a = head(&mut get);
        assert!(a.starts_with("GET /yard HTTP/1.0\r\n") && a.contains("application/x-rtsp-tunnelled"), "{a}");
        get.write_all(b"HTTP/1.0 200 OK\r\nContent-Type: application/x-rtsp-tunnelled\r\n\r\n").unwrap();
        let (mut post, _) = l.accept().unwrap();
        let b = head(&mut post);
        assert!(b.starts_with("POST /yard ") && cookie(&a).is_some() && cookie(&a) == cookie(&b), "{b}");
        let mut asked = Vec::new();
        let mut c = [0; 4];
        let mut request = Vec::new();
        while post.read_exact(&mut c).is_ok() {
            let word = c.iter().filter(|c| **c != b'=').fold(0u32, |w, c| {
                let set = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
                w << 6 | set.iter().position(|s| s == c).unwrap() as u32
            });
            let n = c.iter().filter(|c| **c != b'=').count();
            let bytes = (word << (6 * (4 - n)) << 8).to_be_bytes();
            request.extend_from_slice(&bytes[..n - 1]);
            if request.ends_with(b"\r\n\r\n") {
                let r = String::from_utf8(std::mem::take(&mut request)).unwrap();
                let method = r.split(' ').next().unwrap().to_string();
                let line = |k: &str| r.lines().find(|l| l.starts_with(k)).unwrap_or("").to_string();
                let body = if method == "DESCRIBE" { SDP } else { "" };
                let (n, seq, tr) = (body.len(), line("CSeq"), line("Transport"));
                let sep = if tr.is_empty() { "" } else { "\r\n" };
                write!(get, "RTSP/1.0 200 OK\r\n{seq}\r\nSession: 1\r\n{tr}{sep}Content-Length: {n}\r\n\r\n{body}")
                    .unwrap();
                if method == "PLAY" {
                    let b = rtp(96, 1, 0, &[0x65, 1]);
                    get.write_all(&[b'$', 0, 0, b.len() as u8]).unwrap();
                    get.write_all(&b).unwrap();
                }
                let end = method == "TEARDOWN";
                asked.push(method);
                if end {
                    break;
                }
            }
        }
        asked
    });
    let url = format!("rtsp://127.0.0.1:{port}/yard");
    let mut d = open(&url, &[("rtsp_transport", "http"), ("allowed_media_types", "video")]).unwrap();
    assert_eq!(d.streams().len(), 1);
    assert!(d.read_packet().unwrap().key);
    drop(d);
    assert_eq!(t.join().unwrap(), ["OPTIONS", "DESCRIBE", "SETUP", "PLAY", "TEARDOWN"]);
}

/// A source for Icecast: what it says, and what it hears.
#[test]
fn icecast() {
    let (port, t) = server(|l, _| {
        let mut seen = Vec::new();
        for answer in ["HTTP/1.1 100 Continue", "HTTP/1.0 403 Mountpoint in use", "HTTP/1.0 401 Unauthorized"] {
            let mut p = Peer::accept(&l);
            let r = p.next().unwrap();
            write!(p.s, "{answer}\r\n\r\n").unwrap();
            let mut data = Vec::new();
            let _ = p.s.read_to_end(&mut data);
            seen.push((r.head, data));
        }
        seen
    });
    let url = format!("icecast://:dummypassword@127.0.0.1:{port}/live.ogg");
    let o = options(&[("ice_name", "A\r\nB: c"), ("ice_public", "1")]);
    let mut out = fffmpeg_net::icecast::open_output(&url, &o).unwrap();
    out.write_all(b"OggS and so on").unwrap();
    out.flush().unwrap();
    drop(out);
    for want in ["403 Mountpoint in use", "refuses the user or password"] {
        let e = fffmpeg_net::icecast::open_output(&url, &o).err().unwrap().to_string();
        assert!(e.contains(want) && !e.contains("dummypassword"), "{e}");
    }
    let seen = t.join().unwrap();
    let (head, data) = &seen[0];
    assert!(head.starts_with("PUT /live.ogg HTTP/1.1\r\n") && head.contains("\r\nIce-Name: A  B: c\r\n"), "{head}");
    assert!(head.contains("Content-Type: application/ogg\r\n") && head.contains("Ice-Public: 1\r\n"), "{head}");
    assert_eq!(data, b"OggS and so on");
}
