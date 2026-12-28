//! The `tcp://` and `unix:` protocols at library level, on the loopback interface only.
#![cfg(feature = "sockets")]
use fffmpeg_core::{Error, Input, Options, Output};
use std::io::{ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Once;
use std::time::{Duration, Instant};

fn setup() {
    static ONCE: Once = Once::new();
    ONCE.call_once(fffmpeg_net::register_protocols);
}

fn pattern(len: usize) -> Vec<u8> {
    let mut x = 0x9e37_79b9u32;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x >> 8) as u8
        })
        .collect()
}

fn opts(pairs: &[(&str, &str)]) -> Options {
    let mut o = Options::new();
    for (k, v) in pairs {
        o.set(*k, *v);
    }
    o
}

/// A port for a listener that is created later (by another thread or process). Ports come
/// from below the range the system hands out for `bind(port 0)` and outgoing connections,
/// and every call gets a different one: two tests running side by side can never be given
/// the same port, which asking the system for a free one and closing it cannot promise.
fn free_port() -> u16 {
    use std::sync::atomic::{AtomicU32, Ordering};
    static NEXT: AtomicU32 = AtomicU32::new(0);
    // programs that run at the same time have ports of their own, too
    let base = std::process::id() % 100 * 40;
    loop {
        let port = (26_000 + base + NEXT.fetch_add(1, Ordering::Relaxed) % 40) as u16;
        if TcpListener::bind(("127.0.0.1", port)).is_ok() {
            return port;
        }
    }
}

/// Connect to a listener that another thread is about to create.
fn connect_retry(addr: &str) -> TcpStream {
    let start = Instant::now();
    loop {
        match TcpStream::connect(addr) {
            Ok(s) => return s,
            Err(e) if start.elapsed() > Duration::from_secs(20) => panic!("connect {addr}: {e}"),
            Err(_) => std::thread::sleep(Duration::from_millis(2)),
        }
    }
}

fn io_kind(e: &Error) -> Option<ErrorKind> {
    match e {
        Error::Io(e) => Some(e.kind()),
        _ => None,
    }
}

#[test]
fn tcp_input_connects_and_reads_everything() {
    setup();
    let data = pattern(3_000_000);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("tcp://127.0.0.1:{}", listener.local_addr().unwrap().port());
    let payload = data.clone();
    let server = std::thread::spawn(move || {
        let (mut s, _) = listener.accept().unwrap();
        // Uneven pieces: nothing may depend on how the stream is cut.
        for chunk in payload.chunks(70_001) {
            s.write_all(chunk).unwrap();
        }
    });
    let mut input = Input::open(&url).unwrap();
    assert!(!input.is_seekable());
    assert_eq!(input.size(), None);
    assert_eq!(input.name(), url);
    assert_eq!(input.peek(16).unwrap(), &data[..16]);
    assert_eq!(input.read_to_end().unwrap(), data);
    assert!(input.is_eof());
    server.join().unwrap();
}

#[test]
fn tcp_input_listens() {
    setup();
    let data = pattern(1_500_000);
    for query in ["listen", "listen=1"] {
        let port = free_port();
        let url = format!("tcp://127.0.0.1:{port}?{query}");
        let reader = std::thread::spawn(move || Input::open(&url).unwrap().read_to_end().unwrap());
        connect_retry(&format!("127.0.0.1:{port}")).write_all(&data).unwrap();
        assert_eq!(reader.join().unwrap(), data, "{query}");
    }
    // -listen 1 as an option, the URL without a query; and the form without slashes.
    let port = free_port();
    let url = format!("tcp:127.0.0.1:{port}");
    let reader =
        std::thread::spawn(move || Input::open_with(&url, &opts(&[("listen", "1")])).unwrap().read_to_end().unwrap());
    connect_retry(&format!("127.0.0.1:{port}")).write_all(&data).unwrap();
    assert_eq!(reader.join().unwrap(), data);
}

#[test]
fn tcp_output_connects_and_listens() {
    setup();
    let data = pattern(2_000_000);

    // connect
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url =
        format!("tcp://127.0.0.1:{}?send_buffer_size=262144&tcp_nodelay=1", listener.local_addr().unwrap().port());
    let server = std::thread::spawn(move || {
        let mut v = Vec::new();
        listener.accept().unwrap().0.read_to_end(&mut v).unwrap();
        v
    });
    let mut out = Output::create(&url).unwrap();
    assert!(!out.is_seekable());
    // Small and large writes mixed: the small ones are gathered, the order must hold.
    let mut pos = 0;
    for (i, len) in [1usize, 3, 188, 70_000, 5, 300_000, 64 * 1024, 7].iter().cycle().enumerate() {
        let end = (pos + len).min(data.len());
        out.write(&data[pos..end]).unwrap();
        pos = end;
        if pos == data.len() {
            break;
        }
        if i % 5 == 0 {
            out.flush().unwrap();
        }
    }
    assert_eq!(out.tell(), data.len() as u64);
    assert!(out.seek(0).is_err());
    drop(out);
    assert_eq!(server.join().unwrap(), data);

    // listen
    let port = free_port();
    let url = format!("tcp://127.0.0.1:{port}?listen");
    let payload = data.clone();
    let writer = std::thread::spawn(move || {
        let mut out = Output::create(&url).unwrap();
        out.write(&payload).unwrap();
        out.write(b"tail").unwrap();
        // No flush: dropping the output sends what is still gathered.
    });
    let mut got = Vec::new();
    connect_retry(&format!("127.0.0.1:{port}")).read_to_end(&mut got).unwrap();
    writer.join().unwrap();
    assert_eq!(&got[..data.len()], &data[..]);
    assert_eq!(&got[data.len()..], b"tail");
}

#[test]
fn small_writes_are_not_held_back_for_long() {
    setup();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("tcp://127.0.0.1:{}", listener.local_addr().unwrap().port());
    let mut out = Output::create(&url).unwrap();
    let (mut peer, _) = listener.accept().unwrap();
    peer.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    // A slow trickle (a low bit rate live stream): each packet reaches the peer when the
    // next one is written, without any flush and long before the buffer is full.
    out.write(b"packet-1").unwrap();
    std::thread::sleep(Duration::from_millis(30));
    out.write(b"packet-2").unwrap();
    let mut buf = [0u8; 16];
    peer.read_exact(&mut buf).unwrap();
    assert_eq!(&buf, b"packet-1packet-2");
}

#[test]
fn a_peer_that_sends_and_closes_at_once_is_still_read() {
    setup();
    // The whole stream is sent and the connection closed while we are still connecting.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("tcp://127.0.0.1:{}", listener.local_addr().unwrap().port());
    const ROUNDS: usize = 300;
    let server = std::thread::spawn(move || {
        for n in 0..ROUNDS {
            let (mut s, _) = listener.accept().unwrap();
            s.write_all(&[n as u8; 100]).unwrap();
        }
    });
    for n in 0..ROUNDS {
        let mut input = Input::open(&url).unwrap_or_else(|e| panic!("round {n}: {e}"));
        assert_eq!(input.read_to_end().unwrap(), vec![n as u8; 100], "round {n}");
    }
    server.join().unwrap();
}

#[test]
fn tcp_ipv6_loopback() {
    setup();
    let Ok(listener) = TcpListener::bind("[::1]:0") else {
        eprintln!("skipped: no IPv6 loopback on this machine");
        return;
    };
    let port = listener.local_addr().unwrap().port();
    let data = pattern(400_000);
    let payload = data.clone();
    let server = std::thread::spawn(move || listener.accept().unwrap().0.write_all(&payload).unwrap());
    assert_eq!(Input::open(&format!("tcp://[::1]:{port}")).unwrap().read_to_end().unwrap(), data);
    server.join().unwrap();

    // Listening on the IPv6 loopback, as output.
    let port = free_port();
    let url = format!("tcp://[::1]:{port}?listen");
    let payload = data.clone();
    let writer = std::thread::spawn(move || Output::create(&url).unwrap().write(&payload).unwrap());
    let mut got = Vec::new();
    connect_retry(&format!("[::1]:{port}")).read_to_end(&mut got).unwrap();
    writer.join().unwrap();
    assert_eq!(got, data);
}

#[test]
fn connection_refused_is_reported_at_once() {
    setup();
    let url = format!("tcp://127.0.0.1:{}", free_port());
    let start = Instant::now();
    let err = Input::open(&url).err().expect("nobody listens there");
    assert!(start.elapsed() < Duration::from_secs(4), "took {:?}", start.elapsed());
    assert_eq!(io_kind(&err), Some(ErrorKind::ConnectionRefused), "{err}");
    assert!(err.to_string().contains(&url), "{err}");
    let err = Output::create(&url).err().expect("nobody listens there");
    assert_eq!(io_kind(&err), Some(ErrorKind::ConnectionRefused), "{err}");
}

#[test]
fn listen_timeout_expires() {
    setup();
    let port = free_port();
    for (url, options) in [
        (format!("tcp://127.0.0.1:{port}?listen&listen_timeout=300"), Options::new()),
        (format!("tcp://127.0.0.1:{port}"), opts(&[("listen", "1"), ("listen_timeout", "300")])),
    ] {
        let start = Instant::now();
        let err = Input::open_with(&url, &options).err().expect("nobody connects");
        let took = start.elapsed();
        assert_eq!(io_kind(&err), Some(ErrorKind::TimedOut), "{err}");
        assert!(took >= Duration::from_millis(290) && took < Duration::from_secs(5), "took {took:?}");
        assert!(err.to_string().contains("listen_timeout"), "{err}");
    }
    // The port is free again right away (SO_REUSEADDR where it is needed).
    let url = format!("tcp://127.0.0.1:{port}?listen&listen_timeout=100");
    let err = Output::create(&url).err().expect("nobody connects");
    assert_eq!(io_kind(&err), Some(ErrorKind::TimedOut), "{err}");
}

#[test]
fn rw_timeout_ends_a_read_from_a_stalled_peer() {
    setup();
    for key in ["rw_timeout", "timeout"] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("tcp://127.0.0.1:{}", listener.local_addr().unwrap().port());
        let (release, wait) = std::sync::mpsc::channel::<()>();
        let server = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            s.write_all(&[7u8; 1000]).unwrap();
            // Keep the connection open and silent until the test is done.
            let _ = wait.recv();
        });
        let mut input = Input::open_with(&url, &opts(&[(key, "300000")])).unwrap();
        let mut head = [0u8; 1000];
        input.read_exact(&mut head).unwrap();
        assert_eq!(head, [7u8; 1000]);
        let start = Instant::now();
        let err = input.read_vec(500_000).err().expect("the peer sends nothing more");
        let took = start.elapsed();
        assert_eq!(io_kind(&err), Some(ErrorKind::TimedOut), "{key}: {err}");
        assert!(took >= Duration::from_millis(290) && took < Duration::from_secs(5), "{key}: took {took:?}");
        assert!(err.to_string().contains("timed out"), "{err}");
        drop(release);
        server.join().unwrap();
    }
}

#[test]
fn rw_timeout_ends_a_write_to_a_peer_that_does_not_read() {
    setup();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("tcp://127.0.0.1:{}?timeout=300000", listener.local_addr().unwrap().port());
    let mut out = Output::create(&url).unwrap();
    let (_peer, _) = listener.accept().unwrap();
    let block = vec![0u8; 1 << 20];
    let start = Instant::now();
    // The socket buffers of both ends absorb some megabytes, then the write must give up.
    let err = (0..256).find_map(|_| out.write(&block).err()).expect("the peer never reads");
    assert_eq!(io_kind(&err), Some(ErrorKind::TimedOut), "{err}");
    assert!(start.elapsed() < Duration::from_secs(20), "took {:?}", start.elapsed());
}

#[test]
fn frames_are_read_whole_and_a_cut_frame_is_the_end() {
    setup();
    const FRAME: usize = 640 * 360 * 4;
    let data = pattern(FRAME * 5 + FRAME / 3);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("tcp://127.0.0.1:{}", listener.local_addr().unwrap().port());
    let payload = data.clone();
    let server = std::thread::spawn(move || listener.accept().unwrap().0.write_all(&payload).unwrap());
    let mut input = Input::open(&url).unwrap();
    for n in 0..5 {
        let frame = input.read_vec(FRAME).unwrap();
        assert!(frame == data[n * FRAME..(n + 1) * FRAME], "frame {n}");
        assert_eq!(input.tell(), ((n + 1) * FRAME) as u64);
    }
    // The peer closed in the middle of the sixth frame: end of stream, not an error.
    assert!(input.read_vec(FRAME).unwrap_err().is_eof());
    server.join().unwrap();
}

#[test]
fn bad_urls_and_options_are_rejected() {
    setup();
    for url in ["tcp://127.0.0.1", "tcp://127.0.0.1:notaport", "tcp://[::1:9", "tcp://127.0.0.1:1?timeout=abc"] {
        let err = Input::open(url).err().unwrap_or_else(|| panic!("{url} must fail"));
        assert!(matches!(err, Error::InvalidArgument(_)), "{url}: {err}");
    }
}

#[cfg(unix)]
mod unix {
    use super::*;
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::PathBuf;

    /// A short path: `sun_path` holds about 100 bytes.
    fn sock_path(name: &str) -> PathBuf {
        let p = PathBuf::from(format!("/tmp/fffnet-{}-{name}.sock", std::process::id()));
        let _ = std::fs::remove_file(&p);
        p
    }

    fn connect_retry(path: &PathBuf) -> UnixStream {
        let start = Instant::now();
        loop {
            match UnixStream::connect(path) {
                Ok(s) => return s,
                Err(e) if start.elapsed() > Duration::from_secs(20) => panic!("connect {path:?}: {e}"),
                Err(_) => std::thread::sleep(Duration::from_millis(2)),
            }
        }
    }

    #[test]
    fn unix_input_connects() {
        setup();
        let data = pattern(2_000_000);
        let path = sock_path("in-connect");
        let listener = UnixListener::bind(&path).unwrap();
        let payload = data.clone();
        let server = std::thread::spawn(move || {
            for _ in 0..2 {
                listener.accept().unwrap().0.write_all(&payload).unwrap();
            }
        });
        // Both spellings name the same path.
        for url in [format!("unix:{}", path.display()), format!("unix://{}", path.display())] {
            let mut input = Input::open(&url).unwrap();
            assert!(!input.is_seekable());
            assert_eq!(input.read_to_end().unwrap(), data, "{url}");
        }
        server.join().unwrap();
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn unix_input_listens_and_removes_the_socket_file() {
        setup();
        let data = pattern(1_000_000);
        let path = sock_path("in-listen");
        let url = format!("unix://{}", path.display());
        let reader = std::thread::spawn(move || {
            Input::open_with(&url, &opts(&[("listen", "1")])).unwrap().read_to_end().unwrap()
        });
        connect_retry(&path).write_all(&data).unwrap();
        assert_eq!(reader.join().unwrap(), data);
        assert!(!path.exists(), "the socket file must not be left behind");
    }

    #[test]
    fn unix_output_both_ways() {
        setup();
        let data = pattern(1_200_000);
        // connect
        let path = sock_path("out-connect");
        let listener = UnixListener::bind(&path).unwrap();
        let server = std::thread::spawn(move || {
            let mut v = Vec::new();
            listener.accept().unwrap().0.read_to_end(&mut v).unwrap();
            v
        });
        let mut out = Output::create(&format!("unix:{}", path.display())).unwrap();
        out.write(&data[..10]).unwrap();
        out.write(&data[10..]).unwrap();
        drop(out);
        assert_eq!(server.join().unwrap(), data);
        std::fs::remove_file(&path).unwrap();

        // listen
        let path = sock_path("out-listen");
        let url = format!("unix:{}", path.display());
        let payload = data.clone();
        let writer = std::thread::spawn(move || {
            Output::create_with(&url, &opts(&[("listen", "1")])).unwrap().write(&payload).unwrap()
        });
        let mut got = Vec::new();
        connect_retry(&path).read_to_end(&mut got).unwrap();
        writer.join().unwrap();
        assert_eq!(got, data);
        assert!(!path.exists());
    }

    #[test]
    fn unix_errors_and_timeouts() {
        setup();
        // Nobody there.
        let path = sock_path("missing");
        let err = Input::open(&format!("unix:{}", path.display())).err().expect("no such socket");
        assert_eq!(io_kind(&err), Some(ErrorKind::NotFound), "{err}");

        // Listening with a timeout (milliseconds for this protocol, as in ffmpeg).
        let path = sock_path("listen-timeout");
        let url = format!("unix:{}", path.display());
        let start = Instant::now();
        let err = Input::open_with(&url, &opts(&[("listen", "1"), ("timeout", "300")])).err().expect("nobody connects");
        let took = start.elapsed();
        assert_eq!(io_kind(&err), Some(ErrorKind::TimedOut), "{err}");
        assert!(took >= Duration::from_millis(290) && took < Duration::from_secs(5), "took {took:?}");
        assert!(!path.exists());

        // An existing file is not taken over.
        std::fs::write(&path, b"").unwrap();
        let err = Input::open_with(&url, &opts(&[("listen", "1")])).err().expect("the path exists");
        assert_eq!(io_kind(&err), Some(ErrorKind::AddrInUse), "{err}");
        assert!(path.exists());
        std::fs::remove_file(&path).unwrap();

        // A stalled peer and rw_timeout.
        let path = sock_path("stall");
        let listener = UnixListener::bind(&path).unwrap();
        let url = format!("unix:{}", path.display());
        let mut input = Input::open_with(&url, &opts(&[("rw_timeout", "300000")])).unwrap();
        let (mut peer, _) = listener.accept().unwrap();
        peer.write_all(b"abc").unwrap();
        assert_eq!(input.read_u8().unwrap(), b'a');
        let start = Instant::now();
        let err = input.read_vec(1000).err().expect("only three bytes were sent");
        assert_eq!(io_kind(&err), Some(ErrorKind::TimedOut), "{err}");
        assert!(start.elapsed() >= Duration::from_millis(290));
        std::fs::remove_file(&path).unwrap();
    }
}

#[cfg(not(unix))]
#[test]
fn unix_sockets_are_reported_as_unsupported() {
    setup();
    for err in [Input::open("unix:/tmp/x.sock").err().unwrap(), Output::create("unix:///tmp/x.sock").err().unwrap()] {
        assert!(matches!(err, Error::Unsupported(_)), "{err}");
        assert!(err.to_string().contains("not supported on this platform"), "{err}");
    }
}
