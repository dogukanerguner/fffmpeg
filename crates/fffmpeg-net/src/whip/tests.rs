use super::*;
use fffmpeg_core::{CodecParameters, MediaType};
use std::io::Write;
use std::net::{TcpListener, TcpStream};
use std::process::{Command, Stdio};

fn options(all: &[(&str, &str)]) -> Options {
    let mut o = Options::new();
    all.iter().for_each(|(k, v)| o.set(*k, *v));
    o
}

fn streams() -> Vec<Stream> {
    let mut v = CodecParameters::new(CodecId::H264);
    v.media_type = MediaType::Video;
    v.extradata = [&[0, 0, 0, 1, 0x67, 0x42, 0xc0, 0x1e, 0xd9][..], &[0, 0, 0, 1, 0x68, 0xce, 0x3c]].concat();
    let mut a = CodecParameters::new(CodecId::Opus);
    (a.sample_rate, a.channels) = (48_000, 2);
    [v, a].into_iter().enumerate().map(|(i, params)| Stream::new(i, params, Rational::new(1, 1000))).collect()
}

fn request(s: &mut TcpStream) -> (String, String) {
    let mut b = Vec::new();
    let mut part = [0; 4096];
    loop {
        let text = String::from_utf8_lossy(&b).into_owned();
        if let Some((head, body)) = text.split_once("\r\n\r\n") {
            let len = head
                .lines()
                .filter_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:")?.trim().parse().ok());
            if body.len() >= len.max().unwrap_or(0) {
                return (format!("{head}\r\n"), body.to_string());
            }
        }
        let n = s.read(&mut part).unwrap();
        assert!(n > 0, "the connection ended early");
        b.extend_from_slice(&part[..n]);
    }
}

/// The heads of the requests, the offer, what came, and whether the end was announced.
type Seen = (Vec<String>, String, Vec<Vec<u8>>, bool);

/// The server's answer for these media sections.
fn answer(to: &Login, port: u16, c: &dimpl::DtlsCertificate, setup: &str, media: [&str; 2]) -> String {
    let print = cert::fingerprint("sha-256", &c.certificate).unwrap();
    let text = format!(
        "v=0\r\na=ice-lite\r\n{}a=ice-ufrag:{}\r\na=ice-pwd:{}\r\na=fingerprint:sha-256 {print}\r\na=setup:{setup}\r\n\
         a=candidate:1 1 udp 1 127.0.0.1 {port} typ host\r\n{}",
        media[0], to.name, to.password, media[1],
    );
    let head = "HTTP/1.1 201 Created\r\nContent-Type: application/sdp\r\nLocation: /live/whip/77\r\nConnection: close";
    format!("{head}\r\nContent-Length: {}\r\n\r\n{text}", text.len())
}

/// A server that is made of the same parts; `active`: it begins the handshake.
fn server(active: bool) -> (String, std::thread::JoinHandle<Seen>) {
    let http = TcpListener::bind("127.0.0.1:0").unwrap();
    let at = format!("http://{}/live/whip", http.local_addr().unwrap());
    let run = move || {
        let mut heads = Vec::new();
        let (mut s, _) = http.accept().unwrap();
        let (mut head, mut offer) = request(&mut s);
        if active {
            // It wants to begin, and says so.
            assert!(offer.contains("a=setup:active"));
            let no = "HTTP/1.1 422 Unprocessable Content\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            s.write_all(no.as_bytes()).unwrap();
            s = http.accept().unwrap().0;
            (head, offer) = request(&mut s);
        }
        heads.push(head);
        let theirs = offer::parse(&offer);
        let (login, c) = (Login::new(), cert::generate().unwrap());
        let port = Port::open(65_536).unwrap();
        let number = port.socket.local_addr().unwrap().port();
        let setup = if active { "active" } else { "passive" };
        let media = ["m=video 9 UDP/TLS/RTP/SAVPF 106\r\n", "m=audio 9 UDP/TLS/RTP/SAVPF 111\r\n"];
        s.write_all(answer(&login, number, &c, setup, media).as_bytes()).unwrap();
        drop(s);
        let ends = Ends {
            own: login,
            peer: theirs.login,
            candidates: vec![],
            fingerprints: theirs.fingerprints,
            client: active,
        };
        let mut session = Session::new(ends, c, 64, Arc::default(), Instant::now()).unwrap();
        // (the caller names the way)
        session.obey();
        http.set_nonblocking(true).unwrap();
        let (mut got, mut buf, mut out) = (Vec::new(), [0; 2048], Out::new());
        let (mut asked, begun) = (false, Instant::now());
        loop {
            match port.receive(&mut buf) {
                Some((n, from)) => {
                    session.input(from, &buf[..n], Instant::now(), &mut out);
                    if buf[0] >> 6 == 2 {
                        got.push(buf[..n].to_vec());
                    }
                }
                None => session.poll(Instant::now(), &mut out),
            }
            if !asked && got.len() > 4 {
                asked = true;
                session.send(true, &[0x81, 206, 0, 2, 0, 0, 0, 1, 0, 0, 0, 7], Instant::now(), &mut out);
            }
            port.send(&out);
            out.clear();
            if let Ok((mut s, _)) = http.accept() {
                s.set_nonblocking(false).unwrap();
                heads.push(request(&mut s).0);
                write!(s, "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap();
            }
            let closed = session.failure() == Some("the server closed the connection");
            if closed || begun.elapsed() > Duration::from_secs(20) {
                return (heads, offer, got, closed);
            }
        }
    };
    (at, std::thread::spawn(run))
}

#[test]
fn a_whole_session() {
    for active in [true, false] {
        let (url, thread) = server(active);
        let id = format!("whip test {active}");
        let o = options(&[("authorization", "not-a-token"), (force_key::REQUESTS, &id)]);
        let mut m = muxer(Output::null(&url), &o).unwrap();
        m.write_header(&streams(), &Metadata::new()).unwrap();
        assert_eq!(m.time_base(1), Some(Rational::new(1, 48_000)));
        let wanted = force_key::requests(&id);
        for i in 0..30 {
            let mut data = vec![0, 0, 0, 1, if i == 0 { 0x65 } else { 0x41 }];
            data.resize(3000, i as u8 | 1);
            let tb = Rational::new(1, 1000);
            let (pts, key) = (Some(i * 40), i == 0);
            m.write_packet(&Packet { data, pts, dts: pts, key, time_base: tb, ..Default::default() }).unwrap();
            let sound = Packet { data: vec![0xfc; 80], pts, stream_index: 1, time_base: tb, ..Default::default() };
            m.write_packet(&sound).unwrap();
            std::thread::sleep(Duration::from_millis(10));
        }
        // The server asks once, right at the beginning, and is heard a second after the key picture.
        let begun = Instant::now();
        while !wanted.load(Ordering::Relaxed) {
            assert!(begun.elapsed() < Duration::from_secs(10), "the wish for a key picture did not arrive");
            std::thread::sleep(Duration::from_millis(5));
        }
        m.write_trailer().unwrap();
        let (heads, offer, got, closed) = thread.join().unwrap();
        assert!(heads[0].starts_with("POST /live/whip HTTP/1.1") && heads[1].starts_with("DELETE /live/whip/77 "));
        for h in &heads {
            assert!(h.contains("\r\nAuthorization: Bearer not-a-token\r\n"), "{h}");
        }
        assert!(heads[0].to_ascii_lowercase().contains("content-type: application/sdp"));
        assert!(
            offer.contains("profile-level-id=42c01e")
                && offer.contains(if active { "a=setup:actpass" } else { "a=setup:active" })
        );
        let count = |t: u8| got.iter().filter(|p| p[1] & 0x7f == t).count();
        // (parameter sets apart, then three pieces of each picture)
        assert_eq!((count(VIDEO), count(AUDIO)), (91, 30));
        assert!(got.iter().all(|p| p.len() <= 1200) && got.iter().filter(|p| p[1] == 200).count() >= 2);
        assert!(closed, "active {active}: no goodbye");
    }
}

/// A small TURN server for one caller: how much went each way, and whether the address was given back.
fn turn_server(tcp: bool) -> (u16, std::thread::JoinHandle<(usize, usize, bool)>) {
    use ice::{address_of, xor_address, Message, Writer};
    let udp = UdpSocket::bind("127.0.0.1:0").unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = if tcp { listener.local_addr() } else { udp.local_addr() }.unwrap().port();
    let relayed = UdpSocket::bind("127.0.0.1:0").unwrap();
    let wait = Some(Duration::from_millis(1));
    udp.set_read_timeout(wait).unwrap();
    relayed.set_nonblocking(true).unwrap();
    let run = move || {
        let mut stream = tcp.then(|| listener.accept().unwrap().0);
        stream.iter().for_each(|s| s.set_read_timeout(wait).unwrap());
        let (mut caller, mut got, mut buf) = (None, Vec::new(), [0; 4096]);
        let (mut peer, mut up, mut down) = (None, 0, 0);
        let (key, begun) = (crate::md5::md5(b"me:here:dummy"), Instant::now());
        while begun.elapsed() < Duration::from_secs(20) {
            let mut answers: Vec<Vec<u8>> = Vec::new();
            match &mut stream {
                Some(s) => match s.read(&mut buf) {
                    Ok(0) => break,
                    r => got.extend_from_slice(&buf[..r.unwrap_or(0)]),
                },
                None => {
                    got.clear();
                    if let Ok((n, from)) = udp.recv_from(&mut buf) {
                        caller = Some(from);
                        got.extend_from_slice(&buf[..n]);
                    }
                }
            }
            // (by UDP the padding may be missing)
            while let Some(n) = turn::length(&got).filter(|n| got.len() >= *n || !tcp) {
                let one: Vec<u8> = got.drain(..n.min(got.len())).collect();
                if one[0] == 0x40 {
                    let n = u16::from_be_bytes([one[2], one[3]]) as usize;
                    up += relayed.send_to(&one[4..4 + n], peer.unwrap()).is_ok() as usize;
                    continue;
                }
                let m = Message::parse(&one).unwrap();
                let known = m.is_from(&key);
                let mut a = Writer::new(m.kind | if known { 0x100 } else { 0x110 }, &m.id);
                match (known, m.kind) {
                    (false, _) => {
                        a.put(9, &[0, 0, 4, 1]);
                        a.put(0x14, b"here");
                        a.put(0x15, b"once");
                    }
                    (_, 3) => a.put(0x16, &xor_address(relayed.local_addr().unwrap(), &m.id)),
                    (_, 9) => peer = address_of(m.get(0x12).unwrap(), &m.id),
                    _ if m.get(0xd) == Some(&[0; 4]) => return (up, down, true),
                    _ => {}
                }
                answers.push(a.done(&key));
            }
            while let Ok((n, _)) = relayed.recv_from(&mut buf) {
                let mut m = [&[0x40, 0][..], &(n as u16).to_be_bytes(), &buf[..n]].concat();
                m.resize(m.len().next_multiple_of(4), 0);
                answers.push(m);
                down += 1;
            }
            for a in answers {
                match &mut stream {
                    Some(s) => s.write_all(&a).unwrap(),
                    None => drop(udp.send_to(&a, caller.unwrap())),
                }
            }
        }
        (up, down, false)
    };
    (port, std::thread::spawn(run))
}

#[test]
fn through_a_turn_server() {
    for tcp in [false, true] {
        let (port, turn) = turn_server(tcp);
        let (url, thread) = server(!tcp);
        let place = format!("turn:me:dummy@127.0.0.1:{port}{}", if tcp { "?transport=tcp" } else { "" });
        let o = options(&[("ice_server", &place), ("ice_transport_policy", "relay")]);
        let mut m = muxer(Output::null(&url), &o).unwrap();
        m.write_header(&streams(), &Metadata::new()).unwrap();
        for i in 0..20 {
            let data = vec![0xfc; 80 + i as usize];
            let tb = Rational::new(1, 1000);
            m.write_packet(&Packet { data, pts: Some(i * 20), stream_index: 1, time_base: tb, ..Default::default() })
                .unwrap();
        }
        m.write_trailer().unwrap();
        let (heads, offer, got, closed) = thread.join().unwrap();
        assert!(!offer.contains("a=candidate") && offer.contains("a=ice-options:trickle"), "nobody sees our address");
        assert!(closed && heads.last().unwrap().starts_with("DELETE "), "{heads:?}");
        assert_eq!(got.iter().filter(|p| p[1] & 0x7f == AUDIO).count(), 20);
        let (up, down, given_back) = turn.join().unwrap();
        assert!(up > 25 && down > 3 && given_back, "tcp {tcp}: {up}, {down}, {given_back}");
    }
    let o = options(&[("ice_server", "turn:me:dummy@127.0.0.1:9?transport=tcp"), ("ice_transport_policy", "relay")]);
    let (url, _thread) = server(false);
    let e = muxer(Output::null(&url), &o).unwrap().write_header(&streams(), &Metadata::new()).unwrap_err().to_string();
    assert!(e.contains("127.0.0.1:9") && !e.contains("dummy"), "{e}");
}

#[test]
fn refusals() {
    let url = "http://127.0.0.1:9/x";
    let new = |o: &[(&str, &str)]| muxer(Output::null(url), &options(o));
    for bad in [
        ("whip_flags", "x"),
        ("rtp_history", "5"),
        ("pkt_size", "x"),
        ("handshake_timeout", "-1"),
        ("cert_file", "x"),
        ("ice_server", "http://h"),
        ("ice_transport_policy", "x"),
        ("authorization", "a\r\nb"),
    ] {
        assert!(new(&[bad]).is_err(), "{bad:?}");
    }
    assert!(muxer(Output::null("rtmp://h/a"), &Options::new()).is_err());
    let mut s = streams();
    s[0].params.codec_id = CodecId::Hevc;
    let e = new(&[]).unwrap().write_header(&s, &Metadata::new()).unwrap_err().to_string();
    assert!(e.contains("H.264"), "{e}");
    let mut two = streams();
    two[0] = two[1].clone();
    assert!(new(&[]).unwrap().write_header(&two, &Metadata::new()).unwrap_err().to_string().contains("one sound"));
    assert_eq!(authority("https://u:p@h/x"), "h:443");
    assert_eq!(authority("http://[::1]/x?a"), "[::1]:80");
    assert_eq!(authority("http://[::1]:8889/x"), "[::1]:8889");
}

/// Nobody there: the message says where it was tried, and the session is ended.
#[test]
fn no_way() {
    let http = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/w", http.local_addr().unwrap());
    let t = std::thread::spawn(move || {
        let answer = "v=0\r\nm=video 9 UDP/TLS/RTP/SAVPF 106\r\na=ice-ufrag:u\r\na=ice-pwd:p\r\na=setup:passive\r\n\
             a=fingerprint:sha-256 AA\r\na=candidate:1 1 udp 1 127.0.0.1 9 typ host\r\nm=audio 9 UDP/TLS/RTP/SAVPF 111\r\n";
        let (mut s, _) = http.accept().unwrap();
        request(&mut s);
        write!(
            s,
            "HTTP/1.1 201 Created\r\nLocation: s/1\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{answer}",
            answer.len()
        )
        .unwrap();
        drop(s);
        let (mut s, _) = http.accept().unwrap();
        let head = request(&mut s).0;
        write!(s, "HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n").unwrap();
        head
    });
    let mut m = muxer(Output::null(&url), &options(&[("handshake_timeout", "400")])).unwrap();
    let e = m.write_header(&streams(), &Metadata::new()).unwrap_err().to_string();
    assert!(e.contains("no answer by UDP from 127.0.0.1:9 within 400 ms"), "{e}");
    assert!(t.join().unwrap().starts_with("DELETE /s/1 "));
}

/// `openssl` of at least 1.1.1. CI must have it; elsewhere the test may be left out.
fn openssl() -> bool {
    // Not solved: on GitHub's Windows runner `s_server` says ACCEPT and then counts no connection
    // within 20 seconds; why is not known, and `s_client` was not reached. The handshake on
    // Windows is checked with MediaMTX instead, in both roles: scripts/whip-windows.sh.
    if cfg!(windows) {
        return false;
    }
    let out = Command::new("openssl").arg("version").output().map(|o| String::from_utf8_lossy(&o.stdout).into_owned());
    let there =
        out.is_ok_and(|v| v.starts_with("OpenSSL ") && !v.starts_with("OpenSSL 0") && !v.starts_with("OpenSSL 1.0"));
    assert!(there || std::env::var_os("GITHUB_ACTIONS").is_none(), "CI needs openssl for this test");
    there
}

fn pem(kind: &str, der: &[u8]) -> String {
    let b = crate::base64(der);
    let lines: Vec<&str> = b.as_bytes().chunks(64).map(|c| std::str::from_utf8(c).unwrap()).collect();
    format!("-----BEGIN {kind}-----\n{}\n-----END {kind}-----\n", lines.join("\n"))
}

/// DTLS with a foreign implementation in both roles and with both profiles, and the keys
/// that both sides get from it.
#[test]
fn handshake_with_openssl() {
    if !openssl() {
        eprintln!("skipped: no OpenSSL here");
        return;
    }
    let dir = std::env::temp_dir().join(format!("fff-whip-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let theirs = cert::generate().unwrap();
    let (c, k) = (dir.join("c.pem"), dir.join("k.pem"));
    std::fs::write(&c, pem("CERTIFICATE", &theirs.certificate)).unwrap();
    std::fs::write(&k, pem("PRIVATE KEY", &theirs.private_key)).unwrap();
    let print = cert::fingerprint("sha-256", &theirs.certificate).unwrap();
    for (client, profile, len) in [
        (true, "SRTP_AEAD_AES_128_GCM", 56),
        (true, "SRTP_AES128_CM_SHA1_80", 60),
        (false, "SRTP_AEAD_AES_128_GCM", 56),
        (false, "SRTP_AES128_CM_SHA1_80", 60),
    ] {
        let ours = Port::open(65_536).unwrap();
        let at = format!("127.0.0.1:{}", ours.socket.local_addr().unwrap().port());
        // (a server of openssl has to be told its port)
        let free = UdpSocket::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
        let mut cmd = Command::new("openssl");
        match client {
            true => cmd.args(["s_server", "-accept", &free.to_string(), "-Verify", "1"]),
            false => cmd.args(["s_client", "-connect", &at]),
        };
        cmd.args(["-dtls1_2", "-use_srtp", profile, "-keymatexport", "EXTRACTOR-dtls_srtp"]);
        cmd.args(["-keymatexportlen", &len.to_string(), "-cert"]).arg(&c).arg("-key").arg(&k);
        let mut child =
            cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().expect("openssl starts");
        // What it says is collected, and that it is there is waited for: that can take seconds.
        let mut stdout = child.stdout.take().unwrap();
        let (tell, said) = std::sync::mpsc::channel();
        let reader = std::thread::spawn(move || {
            let (mut all, mut part) = (Vec::new(), [0; 4096]);
            while let Ok(n @ 1..) = stdout.read(&mut part) {
                all.extend_from_slice(&part[..n]);
                let _ = tell.send(());
            }
            all
        });
        if client {
            let _ = said.recv_timeout(Duration::from_secs(30));
        }
        let ends = Ends {
            own: Login::new(),
            peer: Login::new(),
            candidates: vec![],
            fingerprints: vec![("sha-256".into(), print.clone())],
            client,
        };
        let begun = Instant::now();
        let mut s = Session::new(ends, cert::generate().unwrap(), 64, Arc::default(), begun).unwrap();
        s.assume(client.then_some(free));
        let mut buf = [0; 2048];
        while !s.is_ready() && s.failure().is_none() && begun.elapsed() < Duration::from_secs(20) {
            let mut out = Out::new();
            match ours.receive(&mut buf) {
                Some((n, from)) => {
                    s.assume(Some(from));
                    s.input(from, &buf[..n], Instant::now(), &mut out);
                }
                None => s.poll(Instant::now(), &mut out),
            }
            // (its checks for the way are nothing that openssl could answer)
            out.retain(|(_, d)| d[0] >= 20);
            ours.send(&out);
        }
        let (ready, why) = (s.is_ready(), s.failure().map(str::to_string));
        std::thread::sleep(Duration::from_millis(300));
        let mut out = Out::new();
        s.close(&mut out);
        ours.send(&out);
        // it ends with its input, or has to be ended: it is ours
        drop(child.stdin.take());
        std::thread::sleep(Duration::from_millis(300));
        let _ = child.kill();
        let o = child.wait_with_output().unwrap();
        let text =
            format!("{}\n{}", String::from_utf8_lossy(&reader.join().unwrap()), String::from_utf8_lossy(&o.stderr));
        assert!(ready, "client {client}, {profile}: {why:?}\n{text}");
        let hex: String = s.material.iter().map(|b| format!("{b:02X}")).collect();
        let mut exported =
            text.lines().filter_map(|l| l.split_once("Keying material:")).map(|(_, k)| k.trim().to_string());
        assert_eq!(exported.next_back().as_deref(), Some(&hex[..]), "client {client}, {profile}\n{text}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// We watch: a server sends pictures, and one packet gets lost.
#[test]
fn watching() {
    let http = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/live/whep", http.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        let (mut s, _) = http.accept().unwrap();
        let (_, offer) = request(&mut s);
        assert!(offer.contains("a=recvonly") && !offer.contains("a=sendonly") && !offer.contains("a=ssrc"));
        let theirs = offer::parse(&offer);
        assert_eq!(theirs.sections[0].again(96), Some(97));
        let (login, c) = (Login::new(), cert::generate().unwrap());
        let port = Port::open(65_536).unwrap();
        let number = port.socket.local_addr().unwrap().port();
        let video = "m=video 9 UDP/TLS/RTP/SAVPF 96 97\r\na=sendonly\r\na=rtpmap:96 H264/90000\r\n\
            a=fmtp:96 packetization-mode=1\r\na=rtpmap:97 rtx/90000\r\na=fmtp:97 apt=96\r\n";
        let text = answer(&login, number, &c, "passive", [video, "m=audio 0 UDP/TLS/RTP/SAVPF 111\r\na=inactive\r\n"]);
        s.write_all(text.as_bytes()).unwrap();
        drop(s);
        let ends = Ends {
            own: login,
            peer: theirs.login,
            candidates: vec![],
            fingerprints: theirs.fingerprints,
            client: false,
        };
        let wanted = Arc::new(AtomicBool::new(false));
        let mut session = Session::new(ends, c, 64, wanted.clone(), Instant::now()).unwrap();
        session.obey();
        session.agree(vec![Extras { ssrc: 7, again: Some((97, 8)), numbers: None, time: Some(2) }]);
        http.set_nonblocking(true).unwrap();
        let (mut buf, mut out, mut n, mut asked) = ([0; 2048], Out::new(), 0u16, false);
        let begun = Instant::now();
        loop {
            match port.receive(&mut buf) {
                Some((len, from)) => session.input(from, &buf[..len], Instant::now(), &mut out),
                None => session.poll(Instant::now(), &mut out),
            }
            if session.is_ready() && n < 200 {
                // a picture of one packet in each turn
                let head = [&[0x80, 0x80 | 96][..], &n.to_be_bytes(), &(n as u32 * 3000).to_be_bytes(), &[0, 0, 0, 7]];
                let nal = [if n % 10 == 0 { 0x65 } else { 0x41 }, 0x88, n as u8, 1];
                let before = out.len();
                session.send(false, &[&head.concat()[..], &nal].concat(), Instant::now(), &mut out);
                if n == 50 {
                    out.truncate(before);
                }
                n += 1;
            }
            port.send(&out);
            out.clear();
            asked |= wanted.load(Ordering::Relaxed);
            if let Ok((mut s, _)) = http.accept() {
                s.set_nonblocking(false).unwrap();
                let head = request(&mut s).0;
                write!(s, "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap();
                return (head, asked, session.resent);
            }
            assert!(begun.elapsed() < Duration::from_secs(30));
        }
    });
    let mut d = demuxer(fffmpeg_core::Input::null(&url), &Options::new(), |p| (p.width, p.height) = (64, 64)).unwrap();
    assert_eq!((d.streams().len(), d.streams()[0].params.codec_id), (1, CodecId::H264));
    for n in 0..150 {
        let p = d.read_packet().unwrap();
        assert_eq!((p.pts, p.data[p.data.len() - 2]), (Some(n * 3000), n as u8), "in their order, without a hole");
    }
    drop(d);
    let (head, asked, resent) = server.join().unwrap();
    assert!(head.starts_with("DELETE /live/whip/77 ") && asked && resent >= 1);
}

#[path = "../../tests/common/counting.rs"]
mod counting;

/// What a session leaves behind when it is over: nothing. Alone in a process of its own, because
/// what other tests allocate meanwhile would count, too.
#[test]
fn sessions_leave_nothing() {
    if std::env::var_os("WHIP_ALONE").is_none() {
        let mut c = Command::new(std::env::current_exe().unwrap());
        c.args(["whip::tests::sessions_leave_nothing", "--exact", "--nocapture"]).env("WHIP_ALONE", "1");
        let o = c.output().unwrap();
        assert!(o.status.success(), "{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
        eprintln!("{}", String::from_utf8_lossy(&o.stderr));
        return;
    }
    let session = |n: usize| {
        let (url, thread) = server(n.is_multiple_of(2));
        let id = format!("growth {n}");
        let mut m = muxer(Output::null(&url), &options(&[(force_key::REQUESTS, &id)])).unwrap();
        m.write_header(&streams(), &Metadata::new()).unwrap();
        let tb = Rational::new(1, 1000);
        for i in 0..200 {
            let data = [&[0, 0, 0, 1, if i == 0 { 0x65 } else { 0x41 }][..], &[7; 4000]].concat();
            let (pts, key) = (Some(i * 40), i == 0);
            m.write_packet(&Packet { data, pts, dts: pts, key, time_base: tb, ..Default::default() }).unwrap();
            std::thread::sleep(Duration::from_millis(1));
        }
        m.write_trailer().unwrap();
        drop(m);
        thread.join().unwrap();
        // nobody there
        let mut m = muxer(Output::null("http://127.0.0.1:9/x"), &options(&[(force_key::REQUESTS, &id)])).unwrap();
        assert!(m.write_header(&streams(), &Metadata::new()).is_err());
    };
    counting::stays_flat(session);
}
