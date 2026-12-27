//! Output to an HTTP server (one file, and HLS playlists with their segments) and MPEG-TS
//! over UDP, through the `fffmpeg` binary. Everything stays on the loopback interface.
#![cfg(all(feature = "network", feature = "native", feature = "bridges"))]
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Command, Output, Stdio};
use std::sync::{Arc, Mutex};

const FFFMPEG: &str = env!("CARGO_BIN_EXE_fffmpeg");

#[derive(Default)]
struct Store {
    files: HashMap<String, Vec<u8>>,
    requests: Vec<String>,
}

/// A server that keeps what it is sent; paths with "forbidden" are answered with 403.
fn serve() -> (String, Arc<Mutex<Store>>) {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    let store = Arc::new(Mutex::new(Store::default()));
    let s = store.clone();
    std::thread::spawn(move || {
        for c in l.incoming().flatten() {
            let s = s.clone();
            std::thread::spawn(move || while request(&c, &s).is_some() {});
        }
    });
    (url, store)
}

fn request(c: &TcpStream, store: &Mutex<Store>) -> Option<()> {
    // (one byte at a time where it matters is fine: nothing is read ahead of a request)
    let mut r = BufReader::with_capacity(1, c);
    let mut line = || {
        let mut l = String::new();
        r.read_line(&mut l).ok().filter(|n| *n > 0)?;
        Some(l.trim_end().to_string())
    };
    let first = line()?;
    let (mut length, mut chunked) = (0usize, false);
    loop {
        let l = line()?.to_ascii_lowercase();
        if l.is_empty() {
            break;
        }
        if let Some(v) = l.strip_prefix("content-length:") {
            length = v.trim().parse().ok()?;
        }
        chunked |= l.starts_with("transfer-encoding:") && l.contains("chunked");
    }
    let mut body = Vec::new();
    if chunked {
        loop {
            let n = usize::from_str_radix(&line()?, 16).ok()?;
            let mut b = vec![0u8; n + 2];
            (&*c).read_exact(&mut b).ok()?;
            if n == 0 {
                break;
            }
            body.extend_from_slice(&b[..n]);
        }
    } else {
        body.resize(length, 0);
        (&*c).read_exact(&mut body).ok()?;
    }
    let mut parts = first.split(' ');
    let (method, path) = (parts.next()?.to_string(), parts.next()?.to_string());
    let refused = path.contains("forbidden");
    let mut s = store.lock().unwrap();
    s.requests.push(format!("{method} {path}"));
    match method.as_str() {
        _ if refused => {}
        "DELETE" => drop(s.files.remove(&path)),
        _ => drop(s.files.insert(path, body)),
    }
    drop(s);
    let status = if refused { "403 Forbidden" } else { "201 Created" };
    (&*c).write_all(format!("HTTP/1.1 {status}\r\nContent-Length: 0\r\n\r\n").as_bytes()).ok()
}

fn run(args: &str) -> Output {
    Command::new(FFFMPEG)
        .args(["-hide_banner", "-v", "error", "-nostdin", "-y"])
        .args(args.split_whitespace())
        .stdin(Stdio::null())
        .output()
        .unwrap()
}

fn run_ok(args: &str) -> Vec<u8> {
    let o = run(args);
    assert!(o.status.success(), "fffmpeg {args}\n{}", String::from_utf8_lossy(&o.stderr));
    o.stdout
}

const SOURCE: &str = "-f lavfi -i testsrc2=s=160x120:r=25:d=6 -c:v libx264 -b:v 200k -g 25";

#[test]
fn hls_is_pushed_to_a_server() {
    let (url, store) = serve();
    run_ok(&format!("{SOURCE} -f hls -hls_time 1 -hls_list_size 2 -hls_flags delete_segments {url}/a/live.m3u8"));
    let s = store.lock().unwrap();
    assert_eq!(&s.requests[..4], ["PUT /a/live0.ts", "PUT /a/live.m3u8", "PUT /a/live1.ts", "PUT /a/live.m3u8"]);
    assert!(s.requests.iter().any(|r| r == "DELETE /a/live0.ts"), "{:?}", s.requests);
    assert!(!s.files.contains_key("/a/live0.ts"));
    let list = String::from_utf8(s.files["/a/live.m3u8"].clone()).unwrap();
    let segments: Vec<&str> = list.lines().filter(|l| !l.starts_with('#')).collect();
    assert_eq!(segments, ["live4.ts", "live5.ts"], "{list}");
    for f in segments {
        let ts = &s.files[&format!("/a/{f}")];
        assert!(ts.len() % 188 == 0 && ts.chunks(188).all(|p| p[0] == 0x47), "{f}");
    }
}

#[test]
fn hls_fmp4_with_post() {
    let (url, store) = serve();
    run_ok(&format!("{SOURCE} -f hls -hls_time 2 -hls_segment_type fmp4 -method POST {url}/live.m3u8"));
    let s = store.lock().unwrap();
    assert!(s.requests.iter().all(|r| r.starts_with("POST ")), "{:?}", s.requests);
    assert_eq!(&s.files["/init.mp4"][4..8], b"ftyp");
    assert!(s.files.contains_key("/live0.m4s"));
}

#[test]
fn one_file_and_refusals() {
    let (url, store) = serve();
    run_ok(&format!("{SOURCE} -bitexact -f mpegts -method PUT {url}/x.ts"));
    let local = run_ok(&format!("{SOURCE} -bitexact -f mpegts -"));
    {
        let s = store.lock().unwrap();
        assert_eq!(s.requests, ["PUT /x.ts"]);
        assert!(s.files["/x.ts"] == local);
    }
    let o = run(&format!("{SOURCE} -f hls {url}/forbidden/x.m3u8"));
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("403"));
    run_ok(&format!("{SOURCE} -f hls -ignore_io_errors 1 {url}/forbidden/x.m3u8"));
    for wrong in ["-hls_flags single_file", "-hls_flags append_list"] {
        assert!(!run(&format!("{SOURCE} -f hls {wrong} {url}/x.m3u8")).status.success(), "{wrong}");
    }
}

#[test]
fn transport_stream_over_udp() {
    // below the ports that the system hands out; trying it out with `bind` could leave it taken
    // by a program that another test starts at that moment
    let port = 20_000 + std::process::id() % 10_000;
    let rx = Command::new(FFFMPEG)
        .args(["-hide_banner", "-v", "error", "-nostdin", "-timeout", "60000000", "-i"])
        .arg(format!("udp://127.0.0.1:{port}"))
        .args(["-frames:v", "20", "-c", "copy", "-f", "framemd5", "-"])
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    // Send until the receiver has enough: it may start late.
    let mut tx = Command::new(FFFMPEG)
        .args(["-v", "error", "-nostdin", "-re"])
        .args("-f lavfi -i testsrc2=s=160x120:r=25:d=60 -c:v libx264 -b:v 200k -g 25 -f mpegts".split(' '))
        .arg(format!("udp://127.0.0.1:{port}"))
        .stdin(Stdio::null())
        .spawn()
        .unwrap();
    let out = rx.wait_with_output().unwrap();
    let _ = tx.kill();
    let _ = tx.wait();
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    assert_eq!(text.lines().filter(|l| !l.starts_with('#')).count(), 20, "{text}");
}
