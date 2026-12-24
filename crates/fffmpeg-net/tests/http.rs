//! HTTP client tests against an in-process server (no internet access needed).
#![cfg(feature = "http")]
mod common {
    pub mod server;
}
use common::server::{Response, Server};
use fffmpeg_core::{Error, Input, Options};
use fffmpeg_net::http::{HttpClient, HttpOptions};
use std::io::{Read, Seek, SeekFrom};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

fn pattern(len: usize) -> Vec<u8> {
    let mut x = 0x1234_5678u32;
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

fn client(pairs: &[(&str, &str)]) -> HttpClient {
    HttpClient::from_options(&opts(pairs)).unwrap()
}

fn read_all(r: &mut impl Read) -> std::io::Result<Vec<u8>> {
    let mut v = Vec::new();
    r.read_to_end(&mut v)?;
    Ok(v)
}

#[test]
fn range_server_reads_and_seeks() {
    let data = pattern(3_000_000);
    let body = data.clone();
    let srv = Server::start(move |_| Response::ok(body.clone()));
    let mut r = client(&[]).open(&srv.url("/file.bin"), None).unwrap();
    assert!(r.is_seekable());
    assert_eq!(r.size(), Some(data.len() as u64));
    assert_eq!(read_all(&mut r).unwrap(), data);
    // The whole file came from one request that asked for "bytes=0-".
    let reqs = srv.requests();
    assert_eq!(reqs.len(), 1);
    assert_eq!(reqs[0].header("range"), Some("bytes=0-"));

    // Far seeks issue range requests; short forward seeks do not.
    srv.clear_log();
    let mut buf = [0u8; 1000];
    r.seek(SeekFrom::Start(2_500_000)).unwrap();
    r.read_exact(&mut buf).unwrap();
    assert_eq!(buf[..], data[2_500_000..2_501_000]);
    r.seek(SeekFrom::Start(100)).unwrap();
    r.read_exact(&mut buf).unwrap();
    assert_eq!(buf[..], data[100..1100]);
    r.seek(SeekFrom::Current(50_000)).unwrap();
    r.read_exact(&mut buf).unwrap();
    assert_eq!(buf[..], data[51_100..52_100]);
    r.seek(SeekFrom::End(-10)).unwrap();
    assert_eq!(read_all(&mut r).unwrap(), &data[data.len() - 10..]);
    let ranges: Vec<String> = srv.requests().iter().map(|q| q.header("range").unwrap_or("").to_string()).collect();
    assert_eq!(ranges, ["bytes=2500000-", "bytes=100-", "bytes=2999990-"]);
    // Seeking to the end reads nothing and needs no request.
    r.seek(SeekFrom::Start(data.len() as u64)).unwrap();
    assert_eq!(r.read(&mut buf).unwrap(), 0);
}

#[test]
fn server_without_ranges_is_forward_only() {
    let data = pattern(400_000);
    let body = data.clone();
    let srv = Server::start(move |_| Response::no_ranges(body.clone()));
    let mut r = client(&[]).open(&srv.url("/file.bin"), None).unwrap();
    assert!(!r.is_seekable());
    let mut buf = vec![0u8; 5000];
    r.read_exact(&mut buf).unwrap();
    assert_eq!(buf, data[..5000]);
    // Forward: read and discard.
    r.seek(SeekFrom::Start(300_000)).unwrap();
    r.read_exact(&mut buf).unwrap();
    assert_eq!(buf, data[300_000..305_000]);
    assert_eq!(srv.requests().len(), 1);
    // Backward: refused with a clear message.
    let e = r.seek(SeekFrom::Start(10)).unwrap_err();
    assert!(e.to_string().contains("does not support range requests"), "{e}");

    // The Input built on it is a non-seekable stream.
    fffmpeg_net::register_protocols();
    let mut input = Input::open(&srv.url("/file.bin")).unwrap();
    assert!(!input.is_seekable());
    assert_eq!(input.read_to_end().unwrap(), data);
}

#[test]
fn seekable_option_overrides_detection() {
    let data = pattern(100_000);
    let body = data.clone();
    let srv = Server::start(move |_| Response::ok(body.clone()));
    // -seekable 0: no Range header on the first request, forward only.
    let mut r = client(&[("seekable", "0")]).open(&srv.url("/f"), None).unwrap();
    assert!(!r.is_seekable());
    assert_eq!(srv.requests()[0].header("range"), None);
    assert_eq!(read_all(&mut r).unwrap(), data);
}

#[test]
fn input_reads_the_tail_first_like_an_mp4_with_trailing_moov() {
    fffmpeg_net::register_protocols();
    let data = pattern(2_000_000);
    let body = data.clone();
    let srv = Server::start(move |_| Response::ok(body.clone()));
    let mut input = Input::open_with(&srv.url("/movie.mp4"), &Options::new()).unwrap();
    assert!(input.is_seekable());
    assert_eq!(input.size(), Some(data.len() as u64));
    assert_eq!(input.peek(64).unwrap(), &data[..64]);
    input.seek(1_900_000).unwrap();
    assert_eq!(input.read_vec(100_000).unwrap(), data[1_900_000..]);
    assert!(input.is_eof());
    input.seek(40).unwrap();
    assert_eq!(input.read_vec(500_000).unwrap(), data[40..500_040]);
    // Start, tail, and nothing else: the return to offset 40 is served from the buffer or
    // needs one more request at most.
    let n = srv.requests().len();
    assert!((2..=3).contains(&n), "{n} requests");
}

#[test]
fn redirects_are_followed() {
    let data = pattern(10_000);
    let body = data.clone();
    let srv = Server::start(move |req| match req.path.as_str() {
        "/a" => Response::redirect(302, "/dir/b"),
        "/dir/b" => Response::redirect(301, "c?x=1"),
        "/dir/c?x=1" => Response::redirect(307, "/final.bin"),
        "/final.bin" => Response::ok(body.clone()),
        "/loop" => Response::redirect(302, "/loop"),
        _ => Response::status(404),
    });
    let c = client(&[]);
    let mut r = c.open(&srv.url("/a"), None).unwrap();
    assert_eq!(r.final_url(), srv.url("/final.bin"));
    assert_eq!(read_all(&mut r).unwrap(), data);
    let (bytes, final_url) = c.get_all(&srv.url("/a"), 1 << 20).unwrap();
    assert_eq!((bytes, final_url), (data, srv.url("/final.bin")));
    assert!(c.open(&srv.url("/loop"), None).is_err());
}

#[test]
fn http_status_is_reported() {
    let srv = Server::start(|req| match req.path.as_str() {
        "/gone" => Response::status(404),
        "/denied" => Response::status(403),
        _ => Response::status(503),
    });
    let c = client(&[]);
    let e = c.open(&srv.url("/gone"), None).err().unwrap();
    assert_eq!(e.kind(), std::io::ErrorKind::NotFound);
    assert!(e.to_string().contains("HTTP 404 Not Found") && e.to_string().contains("/gone"), "{e}");
    let e = c.open(&srv.url("/denied"), None).err().unwrap();
    assert!(e.to_string().contains("HTTP 403"), "{e}");
    let e = c.get_all(&srv.url("/x"), 100).unwrap_err();
    assert!(e.to_string().contains("HTTP 503"), "{e}");
    // Status errors are not retried, even with -reconnect 1.
    let before = srv.requests().len();
    assert!(client(&[("reconnect", "1")]).open(&srv.url("/gone"), None).is_err());
    assert_eq!(srv.requests().len(), before + 1);
    // Through Input::open the status is part of the error message too.
    fffmpeg_net::register_protocols();
    match Input::open(&srv.url("/gone")) {
        Err(Error::Io(e)) => assert!(e.to_string().contains("404"), "{e}"),
        other => panic!("expected an I/O error, got {:?}", other.err()),
    }
}

#[test]
fn connection_refused_is_an_error() {
    // Bind and drop to get a port nobody listens on.
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let e = client(&[]).open(&format!("http://127.0.0.1:{port}/x"), None).err().unwrap();
    assert!(e.to_string().contains(&format!("127.0.0.1:{port}")), "{e}");
}

#[test]
fn rw_timeout_fires_on_a_stalled_body() {
    let data = pattern(200_000);
    let srv = Server::start(move |_| Response { stall_after: Some(50_000), ..Response::ok(data.clone()) });
    let mut r = client(&[("rw_timeout", "300000")]).open(&srv.url("/stall"), None).unwrap();
    let t = Instant::now();
    let mut got = Vec::new();
    let e = r.read_to_end(&mut got).unwrap_err();
    let elapsed = t.elapsed();
    assert_eq!(e.kind(), std::io::ErrorKind::TimedOut, "{e}");
    assert!(e.to_string().contains("rw_timeout"), "{e}");
    assert_eq!(got.len(), 50_000);
    assert!(elapsed >= Duration::from_millis(250) && elapsed < Duration::from_secs(5), "{elapsed:?}");
    // A timeout is final without -reconnect 1: exactly one request was made.
    assert_eq!(srv.requests().len(), 1);
}

#[test]
fn rw_timeout_fires_when_the_server_never_answers() {
    let srv = Server::start(|_| Response { delay: Duration::from_secs(30), ..Response::ok(vec![1, 2, 3]) });
    let t = Instant::now();
    let e = client(&[("rw_timeout", "300000")]).open(&srv.url("/slow"), None).err().unwrap();
    assert_eq!(e.kind(), std::io::ErrorKind::TimedOut, "{e}");
    assert!(t.elapsed() < Duration::from_secs(5), "{:?}", t.elapsed());
    // `-timeout` is accepted as an alias.
    let t = Instant::now();
    assert!(client(&[("timeout", "300000")]).open(&srv.url("/slow"), None).is_err());
    assert!(t.elapsed() < Duration::from_secs(5));
}

#[test]
fn rw_timeout_applies_to_reused_connections() {
    // The second request travels on the kept-alive connection and is never answered.
    let hits = Arc::new(AtomicUsize::new(0));
    let h = hits.clone();
    let srv = Server::start(move |_| {
        let n = h.fetch_add(1, Ordering::SeqCst);
        Response { delay: Duration::from_secs(if n == 0 { 0 } else { 30 }), ..Response::ok(vec![7; 1000]) }
    });
    let c = client(&[("rw_timeout", "300000")]);
    assert_eq!(c.get_all(&srv.url("/a"), 1 << 20).unwrap().0.len(), 1000);
    let t = Instant::now();
    let e = c.get_all(&srv.url("/b"), 1 << 20).unwrap_err();
    assert_eq!(e.kind(), std::io::ErrorKind::TimedOut, "{e}");
    assert!(t.elapsed() < Duration::from_secs(5), "{:?}", t.elapsed());
    assert_eq!(srv.connections(), 1, "the second request should have reused the connection");
}

#[test]
fn slow_but_alive_responses_do_not_time_out() {
    // Each request answers after 150 ms; the timeout is per read, not for the whole transfer.
    let data = pattern(20_000);
    let body = data.clone();
    let srv = Server::start(move |_| Response { delay: Duration::from_millis(150), ..Response::ok(body.clone()) });
    let c = client(&[("rw_timeout", "1000000")]);
    for _ in 0..3 {
        assert_eq!(c.get_all(&srv.url("/slow"), 1 << 20).unwrap().0, data);
    }
}

#[test]
fn dropped_connection_resumes_with_a_range_request() {
    let data = pattern(500_000);
    let body = data.clone();
    let hits = Arc::new(AtomicUsize::new(0));
    let h = hits.clone();
    let srv = Server::start(move |_| {
        // The first two responses die mid-body.
        let n = h.fetch_add(1, Ordering::SeqCst);
        Response { drop_after: (n < 2).then_some(120_000), ..Response::ok(body.clone()) }
    });
    let mut r = client(&[]).open(&srv.url("/flaky"), None).unwrap();
    assert_eq!(read_all(&mut r).unwrap(), data);
    let ranges: Vec<String> = srv.requests().iter().map(|q| q.header("range").unwrap_or("").to_string()).collect();
    assert_eq!(ranges, ["bytes=0-", "bytes=120000-", "bytes=240000-"]);
}

#[test]
fn dropped_connection_resumes_without_range_support() {
    let data = pattern(300_000);
    let body = data.clone();
    let hits = Arc::new(AtomicUsize::new(0));
    let h = hits.clone();
    let srv = Server::start(move |_| {
        let n = h.fetch_add(1, Ordering::SeqCst);
        Response { drop_after: (n == 0).then_some(100_000), ..Response::no_ranges(body.clone()) }
    });
    let mut r = client(&[]).open(&srv.url("/flaky"), None).unwrap();
    // The server ignores Range: the client skips what it already has.
    assert_eq!(read_all(&mut r).unwrap(), data);
    assert_eq!(srv.requests().len(), 2);
}

#[test]
fn reconnect_is_bounded_and_can_be_disabled() {
    let data = pattern(300_000);
    let body = data.clone();
    let srv = Server::start(move |_| Response { drop_after: Some(1000), ..Response::ok(body.clone()) });
    // -reconnect 0: the first dropped connection is final.
    let mut r = client(&[("reconnect", "0")]).open(&srv.url("/always"), None).unwrap();
    let mut got = Vec::new();
    let e = r.read_to_end(&mut got).unwrap_err();
    assert_eq!(got.len(), 1000);
    assert!(e.to_string().contains("/always"), "{e}");
    assert_eq!(srv.requests().len(), 1);

    // A server that never delivers anything more: bounded attempts, then the error.
    let srv2 = Server::start(move |req| {
        if req.header("range") == Some("bytes=0-") {
            Response { drop_after: Some(1000), ..Response::ok(data.clone()) }
        } else {
            Response { drop_after: Some(0), ..Response::ok(data.clone()) }
        }
    });
    let mut r = client(&[("reconnect_delay_max", "0")]).open(&srv2.url("/dead"), None).unwrap();
    let mut got = Vec::new();
    assert!(r.read_to_end(&mut got).is_err());
    assert_eq!(got.len(), 1000);
    let n = srv2.requests().len();
    assert!((2..=4).contains(&n), "{n} requests");
}

#[test]
fn reconnect_option_retries_timeouts() {
    let data = pattern(100_000);
    let body = data.clone();
    let hits = Arc::new(AtomicUsize::new(0));
    let h = hits.clone();
    let srv = Server::start(move |_| {
        let n = h.fetch_add(1, Ordering::SeqCst);
        Response { stall_after: (n == 0).then_some(30_000), ..Response::ok(body.clone()) }
    });
    let mut r = client(&[("rw_timeout", "300000"), ("reconnect", "1")]).open(&srv.url("/stall-once"), None).unwrap();
    assert_eq!(read_all(&mut r).unwrap(), data);
    let reqs = srv.requests();
    assert_eq!(reqs.len(), 2);
    assert_eq!(reqs[1].header("range"), Some("bytes=30000-"));
}

#[test]
fn stream_without_length_ends_when_the_connection_closes() {
    // A response without a length (like an Icecast or TS-over-HTTP stream).
    let part = pattern(50_000);
    let body = part.clone();
    let srv = Server::start(move |_| Response { until_close: true, ..Response::no_ranges(body.clone()) });
    let mut r = client(&[]).open(&srv.url("/live"), None).unwrap();
    assert!(!r.is_seekable());
    assert_eq!(r.size(), None);
    assert_eq!(read_all(&mut r).unwrap(), part);
    assert_eq!(srv.requests().len(), 1);
}

#[test]
fn reconnect_streamed_continues_a_broken_live_stream() {
    // A chunked live stream whose first connection breaks in the middle of the body.
    let part = pattern(50_000);
    let body = part.clone();
    let hits = Arc::new(AtomicUsize::new(0));
    let h = hits.clone();
    let srv = Server::start(move |_| {
        let n = h.fetch_add(1, Ordering::SeqCst);
        Response { chunked: true, drop_after: (n % 2 == 0).then_some(30_000), ..Response::no_ranges(body.clone()) }
    });
    // Default: the offset cannot be resumed on a stream without range support -> error.
    let mut r = client(&[]).open(&srv.url("/live"), None).unwrap();
    let mut got = Vec::new();
    let e = r.read_to_end(&mut got).unwrap_err();
    assert_eq!(got, part[..30_000]);
    assert!(e.to_string().contains("/live"), "{e}");
    assert_eq!(srv.requests().len(), 1);

    // -reconnect_streamed 1: reconnect and carry on with whatever the server sends now.
    hits.store(0, Ordering::SeqCst);
    srv.clear_log();
    let mut r = client(&[("reconnect_streamed", "1")]).open(&srv.url("/live"), None).unwrap();
    let mut got = Vec::new();
    r.read_to_end(&mut got).unwrap();
    assert_eq!(got.len(), 80_000);
    assert_eq!(got[..30_000], part[..30_000]);
    assert_eq!(got[30_000..], part[..]);
    assert_eq!(srv.requests().len(), 2);
}

#[test]
fn request_headers_are_sent() {
    let srv = Server::start(|_| Response::ok(b"ok".to_vec()));
    let o = [
        ("user_agent", "TestPlayer/9.9 (unit test)"),
        ("headers", "X-Token: abc123\r\nX-Other: two words\r\n"),
        ("referer", "http://referrer.example/page"),
        ("cookies", "sid=42; path=/; domain=127.0.0.1\nother=1; domain=elsewhere.example"),
    ];
    let url = format!("http://user:p%40ss@{}/dir/file", srv.addr);
    client(&o).get_all(&url, 100).unwrap();
    let r = &srv.requests()[0];
    assert_eq!(r.method, "GET");
    assert_eq!(r.path, "/dir/file");
    assert_eq!(r.header("user-agent"), Some("TestPlayer/9.9 (unit test)"));
    assert_eq!(r.header("x-token"), Some("abc123"));
    assert_eq!(r.header("x-other"), Some("two words"));
    assert_eq!(r.header("referer"), Some("http://referrer.example/page"));
    assert_eq!(r.header("cookie"), Some("sid=42"));
    // user:p@ss
    assert_eq!(r.header("authorization"), Some("Basic dXNlcjpwQHNz"));
    assert_eq!(r.header("host"), Some(srv.addr.to_string().as_str()));

    // Defaults: a generic user agent, nothing that identifies the user or the machine.
    srv.clear_log();
    client(&[]).get_all(&srv.url("/x"), 100).unwrap();
    let r = &srv.requests()[0];
    assert_eq!(r.header("user-agent"), Some(format!("fffmpeg/{}", env!("CARGO_PKG_VERSION")).as_str()));
    for h in ["cookie", "authorization", "referer", "from", "x-forwarded-for"] {
        assert_eq!(r.header(h), None, "unexpected {h} header");
    }
    let allowed = ["host", "user-agent", "accept", "range", "connection"];
    for (k, _) in &r.headers {
        assert!(allowed.contains(&k.as_str()), "unexpected default header '{k}'");
    }
}

#[test]
fn keep_alive_reuses_one_connection() {
    let data = pattern(30_000);
    let body = data.clone();
    let srv = Server::start(move |_| Response::ok(body.clone()));
    let c = client(&[]);
    for i in 0..6 {
        assert_eq!(c.get_all(&srv.url(&format!("/seg{i}.ts")), 1 << 20).unwrap().0, data);
    }
    assert_eq!(srv.requests().len(), 6);
    assert_eq!(srv.connections(), 1);

    // -http_persistent 0: one connection per request.
    let srv2 = {
        let body = data.clone();
        Server::start(move |_| Response::ok(body.clone()))
    };
    let c = client(&[("http_persistent", "0")]);
    for i in 0..3 {
        c.get_all(&srv2.url(&format!("/seg{i}.ts")), 1 << 20).unwrap();
    }
    assert_eq!(srv2.connections(), 3);
    assert_eq!(srv2.requests()[0].header("connection"), Some("close"));
}

#[test]
fn chunked_transfer_encoding() {
    let data = pattern(123_457);
    let body = data.clone();
    let srv = Server::start(move |_| Response { chunked: true, ..Response::no_ranges(body.clone()) });
    let c = client(&[]);
    let mut r = c.open(&srv.url("/chunked"), None).unwrap();
    assert_eq!(r.size(), None);
    assert_eq!(read_all(&mut r).unwrap(), data);
    // The connection is reusable after a chunked body.
    assert_eq!(c.get_all(&srv.url("/chunked"), 1 << 20).unwrap().0, data);
    assert_eq!(srv.connections(), 1);
}

#[test]
fn byte_range_windows() {
    let data = pattern(100_000);
    let body = data.clone();
    let srv = Server::start(move |req| {
        if req.path == "/noranges" {
            Response::no_ranges(body.clone())
        } else {
            Response::ok(body.clone())
        }
    });
    let c = client(&[]);
    let mut r = c.open(&srv.url("/file"), Some((5000, 20_000))).unwrap();
    assert_eq!(r.size(), Some(20_000));
    assert_eq!(read_all(&mut r).unwrap(), data[5000..25_000]);
    assert_eq!(srv.requests()[0].header("range"), Some("bytes=5000-24999"));
    // A server that ignores Range still yields exactly the window.
    let mut r = c.open(&srv.url("/noranges"), Some((5000, 20_000))).unwrap();
    assert_eq!(read_all(&mut r).unwrap(), data[5000..25_000]);
    // A window that reaches past the end is cut short by the server.
    let mut r = c.open(&srv.url("/file"), Some((90_000, 50_000))).unwrap();
    assert_eq!(r.size(), Some(10_000));
    assert_eq!(read_all(&mut r).unwrap(), data[90_000..]);
    // A window entirely past the end is empty.
    let mut r = c.open(&srv.url("/file"), Some((200_000, 10))).unwrap();
    assert_eq!(read_all(&mut r).unwrap(), b"");
}

#[test]
fn options_reject_bad_values() {
    assert!(HttpOptions::from_options(&opts(&[("rw_timeout", "soon")])).is_err());
    assert!(HttpOptions::from_options(&opts(&[("headers", "garbage")])).is_err());
}

#[test]
fn unregistered_scheme_is_reported() {
    fffmpeg_net::register_protocols();
    match Input::open("rtmp://example.invalid/live") {
        Err(Error::Unsupported(m)) => assert!(m.contains("'rtmp' protocol"), "{m}"),
        other => panic!("expected Unsupported, got {:?}", other.err()),
    }
}
