//! RTSP input against a scripted server in the same process.
#![cfg(feature = "sockets")]
use fffmpeg_core::{CodecParameters, Demuxer, Error, Input, Options, Packet, Rational, Result};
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
