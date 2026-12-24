//! A tiny in-process HTTP/1.1 server for tests (std only): keep-alive, range requests,
//! redirects, chunked bodies, stalled and dropped responses, and a request log.
#![allow(dead_code)]
use std::io::{Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[derive(Clone, Debug)]
pub struct Request {
    pub method: String,
    /// Path with query string.
    pub path: String,
    /// Header names are lower-cased.
    pub headers: Vec<(String, String)>,
}

impl Request {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
    }
}

#[derive(Clone, Debug, Default)]
pub struct Response {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    /// Honour `Range` requests (206 + Content-Range) and advertise `Accept-Ranges`.
    pub ranges: bool,
    /// Send the body with chunked transfer encoding instead of a Content-Length.
    pub chunked: bool,
    /// Send neither a Content-Length nor chunks: the body ends when the connection closes.
    pub until_close: bool,
    /// Send this many body bytes, then keep the connection open without sending more.
    pub stall_after: Option<usize>,
    /// Send this many body bytes, then close the connection.
    pub drop_after: Option<usize>,
    /// Wait before sending anything.
    pub delay: Duration,
}

impl Response {
    pub fn ok(body: Vec<u8>) -> Response {
        Response { status: 200, body, ranges: true, ..Default::default() }
    }
    pub fn no_ranges(body: Vec<u8>) -> Response {
        Response { status: 200, body, ..Default::default() }
    }
    pub fn status(code: u16) -> Response {
        Response { status: code, body: format!("status {code}").into_bytes(), ..Default::default() }
    }
    pub fn redirect(code: u16, location: &str) -> Response {
        Response { status: code, headers: vec![("Location".into(), location.into())], ..Default::default() }
    }
}

type Handler = dyn Fn(&Request) -> Response + Send + Sync;

pub struct Server {
    pub addr: SocketAddr,
    stop: Arc<AtomicBool>,
    log: Arc<Mutex<Vec<Request>>>,
    connections: Arc<AtomicUsize>,
    accept: Option<std::thread::JoinHandle<()>>,
}

fn reason(code: u16) -> &'static str {
    match code {
        200 => "OK",
        206 => "Partial Content",
        301 => "Moved Permanently",
        302 => "Found",
        307 => "Temporary Redirect",
        403 => "Forbidden",
        404 => "Not Found",
        416 => "Range Not Satisfiable",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "Status",
    }
}

fn read_request(s: &mut TcpStream, stop: &AtomicBool) -> Option<Request> {
    let mut buf = Vec::new();
    let mut b = [0u8; 1];
    loop {
        match s.read(&mut b) {
            Ok(0) => return None,
            Ok(_) => buf.push(b[0]),
            Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {
                if stop.load(Ordering::Relaxed) {
                    return None;
                }
                continue;
            }
            Err(_) => return None,
        }
        if buf.ends_with(b"\r\n\r\n") {
            break;
        }
        if buf.len() > 64 * 1024 {
            return None;
        }
    }
    let text = String::from_utf8_lossy(&buf);
    let mut lines = text.split("\r\n");
    let mut first = lines.next()?.split(' ');
    let method = first.next()?.to_string();
    let path = first.next()?.to_string();
    let headers = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
        .collect();
    Some(Request { method, path, headers })
}

/// `bytes=a-b` / `bytes=a-` → inclusive `(first, last)` clamped to `len`.
fn parse_range(v: &str, len: usize) -> Option<(usize, usize)> {
    let spec = v.trim().strip_prefix("bytes=")?;
    let (a, b) = spec.split_once('-')?;
    let first: usize = a.trim().parse().ok()?;
    let last: usize = if b.trim().is_empty() { len.saturating_sub(1) } else { b.trim().parse().ok()? };
    Some((first, last.min(len.saturating_sub(1))))
}

fn serve(mut s: TcpStream, handler: Arc<Handler>, log: Arc<Mutex<Vec<Request>>>, stop: Arc<AtomicBool>) {
    let _ = s.set_read_timeout(Some(Duration::from_millis(100)));
    let _ = s.set_nodelay(true);
    while let Some(req) = read_request(&mut s, &stop) {
        log.lock().unwrap().push(req.clone());
        let mut resp = handler(&req);
        if !resp.delay.is_zero() {
            let mut left = resp.delay;
            while !left.is_zero() && !stop.load(Ordering::Relaxed) {
                let step = left.min(Duration::from_millis(50));
                std::thread::sleep(step);
                left -= step;
            }
        }
        let total = resp.body.len();
        let mut head_extra = String::new();
        if resp.ranges && resp.status == 200 {
            head_extra.push_str("Accept-Ranges: bytes\r\n");
            if let Some(r) = req.header("range") {
                match parse_range(r, total) {
                    Some((first, last)) if first < total => {
                        resp.status = 206;
                        head_extra.push_str(&format!("Content-Range: bytes {first}-{last}/{total}\r\n"));
                        resp.body = resp.body[first..=last].to_vec();
                    }
                    _ => {
                        resp.status = 416;
                        head_extra.push_str(&format!("Content-Range: bytes */{total}\r\n"));
                        resp.body.clear();
                    }
                }
            }
        }
        let mut head = format!("HTTP/1.1 {} {}\r\n", resp.status, reason(resp.status));
        head.push_str(&head_extra);
        for (k, v) in &resp.headers {
            head.push_str(&format!("{k}: {v}\r\n"));
        }
        if resp.chunked {
            head.push_str("Transfer-Encoding: chunked\r\n");
        } else if resp.until_close {
            head.push_str("Connection: close\r\n");
        } else {
            head.push_str(&format!("Content-Length: {}\r\n", resp.body.len()));
        }
        head.push_str("\r\n");
        if s.write_all(head.as_bytes()).is_err() {
            return;
        }
        if req.method == "HEAD" {
            continue;
        }
        let cut = resp.stall_after.or(resp.drop_after).map(|n| n.min(resp.body.len()));
        let body = &resp.body[..cut.unwrap_or(resp.body.len())];
        let ok = if resp.chunked {
            let mut ok = true;
            for c in body.chunks(1000) {
                ok &= s.write_all(format!("{:x}\r\n", c.len()).as_bytes()).is_ok();
                ok &= s.write_all(c).is_ok();
                ok &= s.write_all(b"\r\n").is_ok();
            }
            if cut.is_none() {
                ok &= s.write_all(b"0\r\n\r\n").is_ok();
            }
            ok
        } else {
            s.write_all(body).is_ok()
        };
        let _ = s.flush();
        if !ok {
            return;
        }
        if resp.stall_after.is_some() {
            while !stop.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(50));
            }
            return;
        }
        if resp.drop_after.is_some() || resp.until_close {
            let _ = s.shutdown(Shutdown::Both);
            return;
        }
    }
}

impl Server {
    pub fn start(handler: impl Fn(&Request) -> Response + Send + Sync + 'static) -> Server {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind test server");
        let addr = listener.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let log = Arc::new(Mutex::new(Vec::new()));
        let connections = Arc::new(AtomicUsize::new(0));
        let handler: Arc<Handler> = Arc::new(handler);
        let (stop2, log2, conn2) = (stop.clone(), log.clone(), connections.clone());
        let accept = std::thread::spawn(move || {
            for conn in listener.incoming() {
                if stop2.load(Ordering::Relaxed) {
                    break;
                }
                let Ok(s) = conn else { continue };
                conn2.fetch_add(1, Ordering::Relaxed);
                let (h, l, st) = (handler.clone(), log2.clone(), stop2.clone());
                std::thread::spawn(move || serve(s, h, l, st));
            }
        });
        Server { addr, stop, log, connections, accept: Some(accept) }
    }

    /// Serve the files of a directory (with range support). `hook` may override a request.
    pub fn serve_dir(
        dir: &std::path::Path,
        hook: impl Fn(&Request) -> Option<Response> + Send + Sync + 'static,
    ) -> Server {
        let dir = dir.to_path_buf();
        Server::start(move |req| {
            if let Some(r) = hook(req) {
                return r;
            }
            let path = req.path.split('?').next().unwrap_or("").trim_start_matches('/');
            if path.contains("..") {
                return Response::status(403);
            }
            match std::fs::read(dir.join(path)) {
                Ok(body) => Response::ok(body),
                Err(_) => Response::status(404),
            }
        })
    }

    pub fn url(&self, path: &str) -> String {
        format!("http://{}{}", self.addr, path)
    }
    /// All requests received so far.
    pub fn requests(&self) -> Vec<Request> {
        self.log.lock().unwrap().clone()
    }
    pub fn requests_for(&self, path_prefix: &str) -> Vec<Request> {
        self.requests().into_iter().filter(|r| r.path.starts_with(path_prefix)).collect()
    }
    pub fn clear_log(&self) {
        self.log.lock().unwrap().clear();
    }
    /// Number of TCP connections accepted so far.
    pub fn connections(&self) -> usize {
        self.connections.load(Ordering::Relaxed)
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        // Unblock the accept loop.
        let _ = TcpStream::connect_timeout(&self.addr, Duration::from_millis(500));
        if let Some(t) = self.accept.take() {
            let _ = t.join();
        }
    }
}
